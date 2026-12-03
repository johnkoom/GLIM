"""Read-only audit of credit, selection, and the fixed candidate bank."""
import hashlib
import itertools
import json
import math
import mmap
import struct
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT/'_glim_context_routes_20260919'
NAMES = ('TRUE', 'SHUFFLE')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(n, v):
    with (HERE/n).open('x', encoding='utf8') as f:
        json.dump(v, f, ensure_ascii=False, indent=2)


def softplus(v):
    return max(v, 0)+math.log1p(math.exp(-abs(v)))


def best(xs, allowed=None):
    k, value = -1, 0.
    for i in (range(len(xs)) if allowed is None else sorted(allowed)):
        if xs[i] < value-1e-9:
            k, value = i, xs[i]
    return k


def check_hashes():
    saved = read(HERE/'LOCK.json')
    assert all(sha(p) == h for p, h in saved['protected'].items())
    assert all(sha(HERE/p) == h for p, h in saved['code'].items())


def gate_of(h, code):
    return 2*((code[h[0]] >> 10) & 1)+((code[h[1]] >> 15) & 1)


def branch_gate_structure(lock):
    values = list(lock['true_codes'].values())
    out = []
    for j, (a, b) in enumerate(lock['pairs']):
        left = {((v >> 10) & 1, (v >> a) & 1) for v in values}
        right = {((v >> 15) & 1, (v >> b) & 1) for v in values}
        gates = [set() for _ in range(4)]
        for (g0, c0), (g1, c1) in itertools.product(left, right):
            gates[2*c0+c1].add(2*g0+g1)
        out.append(dict(candidate=j, pair=[a, b], branch_to_gates=[sorted(v) for v in gates],
                        wholly_recoverable=all(len(v) <= 1 for v in gates)))
    return out


def main():
    protected = [ROOT/'GLIM_DEFAULT_GOAL.md', ROOT/'glim_encoder.py',
                 Path('C:/Users/kenlu/.codex/skills/glim-experiment/SKILL.md')]
    protected += [PARENT/n for n in ('MODEL_LOCK.json', 'WARM_STATE.json', 'FINAL_STATE.json',
                 'DOCUMENT_CHOICES.json', 'PREDICTIONS.json', 'BANK_TRACE.bin', 'TEST.jsonl', 'run.py', 'RESULT.json')]
    dump('LOCK.json', dict(protected={str(p): sha(p) for p in protected},
        code={n: sha(HERE/n) for n in ('CONTRACT.md', 'run.py', 'audit.py', 'watch.py')}))
    started = time.perf_counter()
    lock = read(PARENT/'MODEL_LOCK.json')
    snapshots = {k: read(PARENT/f'{k}_STATE.json') for k in ('WARM', 'FINAL')}
    choices = read(PARENT/'DOCUMENT_CHOICES.json')
    predictions = read(PARENT/'PREDICTIONS.json')
    parent_result = read(PARENT/'RESULT.json')
    structure = branch_gate_structure(lock)
    pure = [v['candidate'] for v in structure if v['wholly_recoverable']]
    identity = {}
    for stage, s in snapshots.items():
        identity[stage] = {}
        for name in NAMES:
            recovered = [sum(1-softplus(v)/math.log(2) for v in row) for row in s['odds'][name]]
            error = max(abs(a-b) for a, b in zip(recovered, s['scores'][name]))
            assert error < 1e-8
            context_sum_error = max(abs(sum(s['context_scores'][name][g][j] for g in range(4))-s['scores'][name][j]) for j in range(64))
            assert context_sum_error < 1e-8
            context_error = 0.
            for j in pure:
                cs = [0.]*4
                for b, gates in enumerate(structure[j]['branch_to_gates']):
                    if gates:
                        cs[gates[0]] += 1-softplus(s['odds'][name][j][b])/math.log(2)
                context_error = max(context_error, max(abs(cs[g]-s['context_scores'][name][g][j]) for g in range(4)))
            assert context_error < 1e-8
            identity[stage][name] = dict(global_score_max_error=error,
                context_sum_max_error=context_sum_error, recoverable_context_max_error=context_error,
                global_winner=best(recovered))
    scores = {n: list(snapshots['WARM']['scores'][n]) for n in NAMES}
    contexts = {n: [list(v) for v in snapshots['WARM']['context_scores'][n]] for n in NAMES}
    allowed = {n: sorted(set(j for j in choices[0]['context_choices'][n] if j >= 0)) for n in NAMES}
    fixed_routes = choices[0]['context_choices']
    codes = {n: {int(c): v for c, v in lock['true_codes' if n == 'TRUE' else 'shuffle_codes'].items()} for n in NAMES}
    bydoc = {r['doc']: r for r in choices}
    warm_hh = sum(snapshots['WARM']['hh'].values())
    trace_index = warm_hh
    metrics = {n: dict(warm_allowed=allowed[n], selected_union=set(), outside_warm_selected=set(),
        choice_slots_different=0, actual_hh_events_different=0, raw_prediction_events_different=0,
        raw_bits_full=0., raw_bits_restricted=0., raw_bits_fixed=0., eos_bits_full=0., eos_bits_restricted=0.,
        full_selected_events={}, original_read_scores_preserved=True) for n in NAMES}
    boundaries, switches = [], []
    previous = None
    previous_record = None
    score_error = 0.
    probability_error = 0.
    with (PARENT/'BANK_TRACE.bin').open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as trace:
        assert len(trace) == parent_result['trace_rows']*128*8
        for row in predictions:
            doc, h, y = row['doc'], row['h'], row['y']
            if doc != previous:
                original = bydoc[doc]
                restricted = {}
                full = {}
                item = dict(doc=doc, choices={})
                for n in NAMES:
                    score_error = max(score_error, max(abs(a-b) for a, b in zip(scores[n], original['score_before'][n])))
                    for g in range(4):
                        score_error = max(score_error, max(abs(a-b) for a, b in zip(contexts[n][g], original['context_score_before'][n][g])))
                    full[n] = [best(v) for v in contexts[n]]
                    restricted[n] = [best(v, allowed[n]) for v in contexts[n]]
                    assert full[n] == original['context_choices'][n]
                    assert best(scores[n]) == original['choices'][n]
                    metrics[n]['selected_union'].update(j for j in full[n] if j >= 0)
                    metrics[n]['outside_warm_selected'].update(j for j in full[n] if j >= 0 and j not in allowed[n])
                    metrics[n]['choice_slots_different'] += sum(a != b for a, b in zip(full[n], restricted[n]))
                    item['choices'][n] = dict(full=full[n][:], restricted=restricted[n][:])
                    if previous_record is not None:
                        for g, (old, new) in enumerate(zip(previous_record['context_choices'][n], full[n])):
                            if old != new:
                                warm_scores = snapshots['WARM']['context_scores'][n][g]
                                old_w = warm_scores[old] if old >= 0 else 0.
                                new_w = warm_scores[new] if new >= 0 else 0.
                                old_c = contexts[n][g][old] if old >= 0 else 0.
                                new_c = contexts[n][g][new] if new >= 0 else 0.
                                switches.append(dict(name=n, doc=doc, gate=g, old=old, new=new,
                                    warm_gap_new_minus_old=new_w-old_w,
                                    current_gap_new_minus_old=new_c-old_c,
                                    old_score_change_since_warm=old_c-old_w,
                                    new_score_change_since_warm=new_c-new_w,
                                    new_outside_warm_set=new not in allowed[n]))
                boundaries.append(item)
                previous = doc
                previous_record = original
            base = row['probabilities']['BASE']
            is_hh = all(0xac00 <= c <= 0xd7a3 for c in h)
            bank = struct.unpack_from('<128d', trace, trace_index*128*8) if is_hh else None
            for offset, n in enumerate(NAMES):
                if is_hh:
                    gate = gate_of(h, codes[n])
                    values = bank[offset*64:(offset+1)*64]
                    j, k, frozen_j = full[n][gate], restricted[n][gate], fixed_routes[n][gate]
                    actual = values[j] if j >= 0 else base
                    limited = values[k] if k >= 0 else base
                    frozen = values[frozen_j] if frozen_j >= 0 else base
                    metrics[n]['actual_hh_events_different'] += j != k
                    tag = str(j)
                    metrics[n]['full_selected_events'][tag] = metrics[n]['full_selected_events'].get(tag, 0)+1
                    for candidate, prob in enumerate(values):
                        delta = math.log2(base/prob)
                        scores[n][candidate] += delta
                        contexts[n][gate][candidate] += delta
                else:
                    actual = limited = frozen = base
                probability_error = max(probability_error, abs(actual-row['probabilities']['CONTEXT_'+n]))
                kind = 'eos' if y == 0x110000 else 'raw'
                metrics[n][kind+'_bits_full'] -= math.log2(actual)
                metrics[n][kind+'_bits_restricted'] -= math.log2(limited)
                if kind == 'raw':
                    metrics[n]['raw_bits_fixed'] -= math.log2(frozen)
                    metrics[n]['raw_prediction_events_different'] += actual != limited
            if is_hh:
                trace_index += 1
        assert trace_index == parent_result['trace_rows']
    assert score_error < 1e-8 and probability_error == 0
    for n in NAMES:
        final = snapshots['FINAL']
        score_error = max(score_error, max(abs(a-b) for a, b in zip(scores[n], final['scores'][n])))
        for g in range(4):
            score_error = max(score_error, max(abs(a-b) for a, b in zip(contexts[n][g], final['context_scores'][n][g])))
        metrics[n]['selected_union'] = sorted(metrics[n]['selected_union'])
        metrics[n]['outside_warm_selected'] = sorted(metrics[n]['outside_warm_selected'])
        for k in ('full', 'restricted', 'fixed'):
            metrics[n]['raw_bpc_'+k] = metrics[n]['raw_bits_'+k]/parent_result['raw_characters']
        metrics[n]['restricted_minus_full_raw_bits'] = metrics[n]['raw_bits_restricted']-metrics[n]['raw_bits_full']
        assert abs(metrics[n]['raw_bpc_full']-parent_result['raw_bpc']['CONTEXT_'+n]) < 1e-10
    assert score_error < 1e-8
    result = dict(status='AUDIT_COMPLETE', exact_score_identity=identity,
        wholly_recoverable_candidates=pure, mixed_gate_candidates=64-len(pure),
        mixed_gate_branches=sum(len(gs)>1 for v in structure for gs in v['branch_to_gates']),
        boundary_count=len(boundaries), test_hh=trace_index-warm_hh, all_test_events=len(predictions),
        maximum_replayed_score_error=score_error, maximum_replayed_probability_error=probability_error,
        warm_restricted_trace_diagnostic=metrics, switches=switches,
        elapsed_seconds=time.perf_counter()-started,
        note='Read-only historical trace audit. No new candidate learning, new generalization score, measured speedup, or GLIM ownership claim.')
    check_hashes()
    dump('BRANCH_GATE_STRUCTURE.json', structure)
    dump('DOCUMENT_BOUNDARIES.json', boundaries)
    dump('RESULT.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
