"""One pre-registered C diagnostic, plus a non-learning finite A precheck."""
import hashlib
import importlib.util
import json
import math
import time
from collections import Counter
from pathlib import Path
from model import Prior, PARTITIONS, collect, deep, digest, evaluate, fit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / '_glim_context_routes_20260919'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(name, value):
    with (HERE/name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(name):
    return [json.loads(s) for s in (SOURCE/name).read_text(encoding='utf8').splitlines()]


def events(records, hh_only):
    out = []
    for r in records:
        h = [-2, -1]
        for y in [*map(ord, r['text']), 0x110000]:
            if not hh_only or all(0xac00 <= c <= 0xd7a3 for c in h):
                out.append([h[0], h[1], y, r['document_id']])
            h = [h[1], y]
    return out


def a_precheck(codes):
    vals = [(codes[0xac00+j*28] >> 23) & ((1<<14)-1) for j in range(21)]
    columns = [tuple((v>>b)&1 for v in vals) for b in range(14)]
    eligible = [b for b in range(14) if len(set(columns[b])) == 2
                and sum(c == columns[b] for c in columns) == 1]
    b = min(eligible)
    mask = ((1<<14)-1) ^ (1<<b)
    changed = [[i, j] for i in range(21) for j in range(21)
               if ((vals[i] ^ vals[j]) & mask == 0) != (vals[i] == vals[j])]
    return dict(eligible_absolute_bits=[b+23 for b in eligible], deleted_absolute_bit=b+23,
                jung_codes=vals, changed_equality_pairs=changed,
                status='INPUT_INVALID_AS_NEW_RELATION' if not changed else 'DISTINCT_RELATION',
                scope='No A learning was run; this checks the submitted refined-target definition.')


def main():
    started = time.perf_counter()
    lock = read(HERE/'LOCK.json')
    for path, expected in lock['sha256'].items():
        assert sha(Path(path)) == expected, path
    spec = importlib.util.spec_from_file_location('canonical_glim', ROOT/'glim_encoder.py')
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    oldlock = read(SOURCE/'MODEL_LOCK.json')
    # Canonical strings are converted independently to TRUE integers and TOKEN condition tables.
    strings = {c: encoder.encode_syllable(chr(c)) for c in range(0xac00, 0xd7a4)}
    assert all(isinstance(v, str) and len(v) == 58 for v in strings.values())
    codes = {c: int(v, 2) for c, v in strings.items()}
    assert codes == {int(k): v for k, v in oldlock['true_codes'].items()}
    token = [(int(strings[c][-11]), int(strings[c][-16])) for c in range(0xac00, 0xd7a4)]
    shuffled = {int(k): v for k, v in oldlock['shuffle_codes'].items()}
    assert set(shuffled.values()) == set(codes.values()) and len(set(codes.values())) == 11172
    write('A_FINITE_PRECHECK.json', a_precheck(codes))
    codec_seconds = time.perf_counter()-started

    t = time.perf_counter()
    source_rows = rows('FIT.jsonl')
    warm = oldlock['warm_documents']
    prior_ids, fit_ids = warm[:13], warm[13:]
    rank = {d: i for i, d in enumerate(warm)}
    warm_rows = sorted((r for r in source_rows if r['document_id'] in rank),
                       key=lambda r: rank[r['document_id']])
    prior_rows = [r for r in warm_rows if r['document_id'] in prior_ids]
    fit_rows = [r for r in warm_rows if r['document_id'] in fit_ids]
    test_rows = rows('TEST.jsonl')
    test_ids = list(dict.fromkeys(r['document_id'] for r in test_rows))
    assert not set(prior_ids)&set(fit_ids) and not set(warm)&set(test_ids)
    prior_events = events(prior_rows, False)
    prior = dict(alpha0=32, counts=dict(Counter(e[2] for e in prior_events)))
    raw = {'NATURAL': dict(fit=events(fit_rows, True), test=events(test_rows, True), prior=prior)}
    assert len(raw['NATURAL']['test']) == 6838
    provenance = dict(prior_documents=prior_ids, fit_documents=fit_ids, test_documents=test_ids,
                      prior_all_events=len(prior_events), fit_hh_events=len(raw['NATURAL']['fit']),
                      test_hh_events=len(raw['NATURAL']['test']),
                      test_status='ALREADY_EXPOSED_DEVELOPMENT', document_overlap=0)
    hashed = [set(hashlib.sha256(r['text'].encode('utf8')).hexdigest() for r in rs if r['text'].strip())
              for rs in (prior_rows, fit_rows, test_rows)]
    provenance['paragraph_hash_overlaps'] = {'prior_fit': len(hashed[0]&hashed[1]),
                                            'prior_test': len(hashed[0]&hashed[2]),
                                            'fit_test': len(hashed[1]&hashed[2])}
    chars = list(map(ord, '가나다라'))
    representatives = [(min(c for c in codes if (codes[c]>>10)&1 == a//2),
                        min(c for c in codes if (codes[c]>>15)&1 == a%2)) for a in range(4)]
    for case in ('SAME', 'CROSS', 'SEPARATE'):
        raw[case] = dict(prior=dict(alpha0=2, symbols=chars))
        for split in ('fit', 'test'):
            data = []
            for a in range(4):
                label = 0 if case == 'SAME' else ((a in (1,2)) if case == 'CROSS' else a)
                ys = [y for i, y in enumerate(chars) for _ in range(224 if i == label else 32)]
                for i, y in enumerate(ys):
                    key = hashlib.sha256(f'{case}/{split}/{a}/{i}'.encode()).hexdigest()
                    data.append((key, [*representatives[a], y, f'{case}_{split}']))
            raw[case][split] = [r for _, r in sorted(data)]
    write('RAW_FIXTURES.json', raw)
    write('PROVENANCE.json', provenance)
    preparation_seconds = time.perf_counter()-t

    def encode(data, rep):
        if rep == 'TOKEN_INFO':
            return [[2*token[u-0xac00][0]+token[v-0xac00][1], y, doc] for u,v,y,doc in data]
        book = codes if rep == 'TRUE' else shuffled
        return [[2*((book[u]>>10)&1)+((book[v]>>15)&1), y, doc] for u,v,y,doc in data]

    results = {}
    all_states = {}
    max_state = 0
    for case in ('SAME', 'CROSS', 'SEPARATE', 'NATURAL'):
        data = raw[case]
        pr = Prior(data['prior'])
        for rep in ('TRUE', 'TOKEN_INFO', 'SHUFFLE') if case == 'NATURAL' else ('TRUE', 'TOKEN_INFO'):
            name = case+'_'+rep
            t = time.perf_counter()
            train = encode(data['fit'], rep)
            test = encode(data['test'], rep)
            encoded_seconds = time.perf_counter()-t
            t = time.perf_counter()
            state = fit(train, pr)
            fit_seconds = time.perf_counter()-t
            before = digest(state)
            t = time.perf_counter()
            outcome, predictions, arm_models = evaluate(state, test, pr)
            evaluate_seconds = time.perf_counter()-t
            after = digest(state)
            assert before == after
            state.update(prior=data['prior'], case=case, representation=rep,
                         frozen_before_sha256=before, frozen_after_sha256=after)
            write(name+'_STATE.json', state)
            write(name+'_PREDICTIONS.json', predictions)
            all_states[name] = state
            outcome.update(selected=state['selected'], groups=max(state['selected'])+1,
                           train_events=len(train), test_events=len(test),
                           train_atom_counts=[sum(c.values()) for c in state['atoms']],
                           test_atom_counts=[sum(e[0] == a for e in test) for a in range(4)],
                           input_encoding_seconds=encoded_seconds, fit_select_seconds=fit_seconds,
                           evaluation_seconds=evaluate_seconds,
                           memory_bytes=dict(state_with_prior=deep(state), encoded_train_test=deep((train,test)),
                                             comparison_arm_models=deep(arm_models),
                                             state_codec_raw_encoded_deduplicated=deep((state, codes if rep=='TRUE' else token if rep=='TOKEN_INFO' else shuffled,data,train,test))))
            outcome['gain_full_minus_selected_bits_per_event'] = (
                outcome['metrics']['FULL']['bits_per_event']-outcome['metrics']['SELECTED']['bits_per_event'])
            outcome['documents_strictly_improved_over_full'] = sum(
                d['gain_full_minus_selected_bits'] > 1e-10 for d in outcome['documents'].values())
            if case == 'NATURAL':
                passed = (outcome['groups'] < 4 and outcome['gain_full_minus_selected_bits_per_event'] >= .01
                          and outcome['documents_strictly_improved_over_full'] >= 9)
                outcome['sharing_signal_gate'] = passed
                outcome['status'] = 'LIMITED_SIGNAL_DEVELOPMENT' if passed else 'NO_GAIN_IN_SCOPE'
            else:
                expected = {'SAME':[0,0,0,0], 'CROSS':[0,1,1,0], 'SEPARATE':[0,1,2,3]}[case]
                outcome['expected_partition_match'] = state['selected'] == expected
                outcome['cross_gain_gate'] = case != 'CROSS' or all(
                    outcome['metrics'][k]['bits_per_event']-outcome['metrics']['SELECTED']['bits_per_event'] >= .05
                    for k in ('POOL','FIRST','SECOND'))
            results[name] = outcome
            max_state = max(max_state, deep((state, arm_models, train, test)))
    matched = {}
    for case in raw:
        a = read(HERE/(case+'_TRUE_PREDICTIONS.json'))
        b = read(HERE/(case+'_TOKEN_INFO_PREDICTIONS.json'))
        matched[case] = dict(probabilities_exact=a == b,
                             selected_exact=results[case+'_TRUE']['selected']==results[case+'_TOKEN_INFO']['selected'])
        assert all(matched[case].values())
    write('RESULT.json', dict(scope='Four-atom frozen component diagnostic, not full LM or fresh evaluation',
                            variants=results, matched_token_checks=matched,
                            codec_and_import_seconds=codec_seconds, preparation_seconds=preparation_seconds,
                            memory_bytes=dict(raw_fixtures=deep(raw), source_fit_rows=deep(source_rows),
                                              canonical_strings=deep(strings), true_codec=deep(codes),
                                              token_codec=deep(token), shuffle_codec=deep(shuffled),
                                              max_variant_state_models_encoded=max_state,
                                              partition_metadata=deep(PARTITIONS), retained_states=deep(all_states)),
                            run_total_seconds=time.perf_counter()-started))
    print(json.dumps({k: dict(selected=v['selected'], gain=v['gain_full_minus_selected_bits_per_event'],
                             status=v.get('status','SYNTHETIC_CHECK')) for k,v in results.items()}))


if __name__ == '__main__':
    main()
