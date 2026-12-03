"""Natural, lexically purged analogical completion; see the frozen CONTRACT."""
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from glim_encoder import encode_syllable

U = 11172
ARMS = ['GLOBAL', 'SOURCE', 'TARGET', 'BACKOFF', 'TOKEN', 'JAMO', 'TRUE', 'SHUFFLE']
TABLE_ARMS = ['SOURCE', 'TARGET', 'TOKEN', 'JAMO', 'TRUE', 'SHUFFLE']
FIT = ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl'
EVAL = ROOT/'_glim_context_routes_20260919/TEST.jsonl'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name, value):
    with (HERE/name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, separators=(',', ':'))

def read(p):
    return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]

def extract(rows):
    occurrences = []
    chunks = 0
    for row in rows:
        for m in re.finditer(r'\S+', row['text']):
            chunks += 1
            if re.fullmatch('[가-힣]{3,16}', m[0]):
                occurrences.append(dict(document_id=row['document_id'], paragraph_id=row['paragraph_id'],
                                        start=m.start(), end=m.end(), word=m[0]))
    assert chunks <= 30000
    groups = defaultdict(lambda: defaultdict(Counter))
    for o in occurrences:
        word = o['word']
        groups[word[:-2]][word[-2]][word[-1]] += 1
    return occurrences, {b: g for b, g in sorted(groups.items()) if len(g) >= 2}, chunks

def events(groups):
    out = []
    for B, g in sorted(groups.items()):
        n = len(g)*(len(g)-1)
        for a, source in sorted(g.items()):
            for c, target in sorted(g.items()):
                if a == c:
                    continue
                for b, s in sorted(source.items()):
                    for y, t in sorted(target.items()):
                        w = (1/n)*(s/sum(source.values()))*(t/sum(target.values()))
                        out.append(dict(B=B, a=a, b=b, c=c, y=y, weight=w))
                        assert len(out) <= 100000
    return out

def roles(ch):
    x = ord(ch)-0xAC00
    return (x//588, (x//28)%21, x%28)

def key(arm, a, b, c, codes, shuffled):
    if arm == 'SOURCE': v = [b]
    elif arm == 'TARGET': v = [c]
    elif arm == 'TOKEN': v = [a, c, b]
    elif arm == 'JAMO':
        v = [[(i, x, y) for i, (x, y) in enumerate(zip(roles(a), roles(c))) if x != y], b]
    else:
        book = codes if arm == 'TRUE' else shuffled
        x, y = book[a], book[c]
        v = [x & ~y, y & ~x, b]
    return json.dumps(v, ensure_ascii=False, separators=(',', ':'))

def fit(train_events, occurrences, codes, shuffled):
    q = Counter(o['word'][-1] for o in occurrences)
    tables = {a: defaultdict(Counter) for a in TABLE_ARMS}
    for e in train_events:
        for arm in TABLE_ARMS:
            tables[arm][key(arm, e['a'], e['b'], e['c'], codes, shuffled)][e['y']] += e['weight']
    return dict(q=q, tables={a: dict(t) for a, t in tables.items()})

def probabilities(model, e, codes, shuffled):
    y = e['y']
    q = (model['q'].get(y, 0)+1/U)/(sum(model['q'].values())+1)
    out = {'GLOBAL': q}
    for arm in TABLE_ARMS:
        row = model['tables'][arm].get(key(arm, e['a'], e['b'], e['c'], codes, shuffled), {})
        prior = q if arm in ('SOURCE', 'TARGET') else (out['SOURCE']+out['TARGET'])/2
        out[arm] = (row.get(y, 0)+prior)/(sum(row.values())+1)
    out['BACKOFF'] = (out['SOURCE']+out['TARGET'])/2
    return out

def evaluate(es, model, codes, shuffled, known_pairs):
    records, families = [], defaultdict(lambda: Counter())
    hits = Counter()
    novel = Counter()
    novel_weight = 0.0
    for e in es:
        ps = probabilities(model, e, codes, shuffled)
        records.append(dict(**e, probabilities=ps))
        for arm in ARMS:
            assert 0 < ps[arm] <= 1
            loss = -e['weight']*math.log2(ps[arm])
            families[e['B']][arm] += loss
            if (e['a'], e['c']) not in known_pairs:
                novel[arm] += loss
        if (e['a'], e['c']) not in known_pairs:
            novel_weight += e['weight']
        for arm in TABLE_ARMS:
            if key(arm, e['a'], e['b'], e['c'], codes, shuffled) in model['tables'][arm]:
                hits[arm] += e['weight']
    n = len(families)
    scores = {a: sum(f[a] for f in families.values())/n if n else None for a in ARMS}
    gains = {}
    for arm, base in [('TOKEN','BACKOFF'), ('JAMO','BACKOFF'), ('TRUE','BACKOFF'),
                      ('TRUE','TOKEN'), ('TRUE','JAMO'), ('TRUE','SHUFFLE')]:
        ds = {B: f[base]-f[arm] for B, f in families.items()}
        gains[f'{arm}_vs_{base}'] = dict(mean_bits=scores[base]-scores[arm] if n else None,
                                        wins=sum(v > 1e-12 for v in ds.values()), families=n,
                                        losses_by_family=ds)
    result = dict(families=n, event_rows=len(es), bits_per_family=scores, gains=gains,
                  row_hit_fraction={a: hits[a]/n if n else None for a in TABLE_ARMS},
                  novel_input_pairs=len({(e['a'],e['c']) for e in es if (e['a'],e['c']) not in known_pairs}),
                  novel_query_weight=novel_weight,
                  novel_query_bits={a: novel[a]/novel_weight if novel_weight else None for a in ARMS})
    return result, records, dict(families)

def main():
    start = time.perf_counter()
    lock = json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    for p, sha in lock['protected'].items():
        assert digest(Path(p)) == sha, p
    fit_rows = read(FIT)
    assert len({r['document_id'] for r in fit_rows}) == 51
    fit_o, fit_g, fit_chunks = extract(fit_rows)
    fit_events = events(fit_g)
    chars = [chr(0xAC00+i) for i in range(U)]
    codes = {c: int(encode_syllable(c), 2) for c in chars}
    order = sorted(chars, key=lambda c: hashlib.sha256(('GLIM-word-transfer-20260927:'+c).encode()).digest())
    shuffled = {c: codes[d] for c, d in zip(chars, order)}
    model = fit(fit_events, fit_o, codes, shuffled)
    save('FIT_OCCURRENCES.json', fit_o)
    save('FIT_EVENTS.json', fit_events)
    save('MODEL.json', model)
    save('CODEBOOK.json', dict(true=codes, shuffle=shuffled))
    save('MODEL_LOCK.json', dict(model_sha256=digest(HERE/'MODEL.json'),
                                codebook_sha256=digest(HERE/'CODEBOOK.json'),
                                fit_events_sha256=digest(HERE/'FIT_EVENTS.json'),
                                statement='All tables frozen before EVAL is read. No EVAL adaptation.'))
    model = json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    # First EVAL read in this script occurs only after the model lock above.
    eval_raw = read(EVAL)
    assert not ({r['document_id'] for r in fit_rows} & {r['document_id'] for r in eval_raw})
    assert len({r['document_id'] for r in fit_rows+eval_raw}) <= 68
    assert sum(len(r['text']) for r in fit_rows+eval_raw) <= 100000
    fit_text = {r['text'] for r in fit_rows}
    eval_rows = [r for r in eval_raw if r['text'] not in fit_text]
    eval_o, eval_g, eval_chunks = extract(eval_rows)
    rejected = {B: [r['paragraph_id'] for r in fit_rows if B in r['text']]
                for B in eval_g if any(B in s for s in fit_text)}
    clean_g = {B:g for B,g in eval_g.items() if B not in rejected}
    clean_events = events(clean_g)
    known_pairs = {(e['a'], e['c']) for e in fit_events}
    all_result, _, _ = evaluate(events(eval_g), model, codes, shuffled, known_pairs)
    clean_result, records, family_losses = evaluate(clean_events, model, codes, shuffled, known_pairs)
    clean_docs = sorted({o['document_id'] for o in eval_o if o['word'][:-2] in clean_g})
    coverage_pass = len(clean_g) >= 20 and len(clean_docs) >= 8
    def signal(name):
        g = clean_result['gains'][name]
        return g['mean_bits'] is not None and g['mean_bits'] >= .02 and g['wins'] > .6*g['families']
    relation = coverage_pass and any(signal(a+'_vs_BACKOFF') for a in ['TOKEN','JAMO','TRUE'])
    glim = coverage_pass and clean_result['novel_input_pairs'] >= 10 and all(
        signal('TRUE_vs_'+a) for a in ['TOKEN','JAMO','SHUFFLE'])
    verdict = 'INCONCLUSIVE_SAMPLE' if not coverage_pass else ('LIMITED_SIGNAL' if relation or glim else 'NO_GAIN_IN_SCOPE')
    save('EVAL_OCCURRENCES.json', eval_o)
    save('PURGED_FAMILIES.json', rejected)
    save('EVAL_EVENTS_AND_PROBABILITIES.json', records)
    save('FAMILY_LOSSES.json', family_losses)
    stats = {a: dict(rows=len(t), cells=sum(len(v) for v in t.values()),
                     serialized_bytes=len(json.dumps(t,ensure_ascii=False,separators=(',',':')).encode('utf8')))
             for a,t in model['tables'].items()}
    result = dict(verdict=verdict, execution_status='COMPLETED_PENDING_INDEPENDENT_AUDIT',
                  coverage_pass=coverage_pass, relation_signal=relation, glim_additional_signal=glim,
                  input=dict(fit_documents=51, eval_documents=len({r['document_id'] for r in eval_raw}),
                             fit_chars=sum(len(r['text']) for r in fit_rows), eval_chars=sum(len(r['text']) for r in eval_raw),
                             fit_whitespace_chunks=fit_chunks, eval_whitespace_chunks_after_duplicate_purge=eval_chunks,
                             fit_eligible_occurrences=len(fit_o), eval_eligible_occurrences=len(eval_o),
                             fit_eligible_words=len({o['word'] for o in fit_o}),
                             fit_relation_families=len(fit_g), fit_event_rows=len(fit_events),
                             exact_duplicate_eval_paragraphs=len(eval_raw)-len(eval_rows),
                             eval_relation_families_before_purge=len(eval_g), purged_families=len(rejected),
                             clean_documents=clean_docs),
                  primary=clean_result, unpurged_development_only=all_result, model_tables=stats,
                  model_file_bytes=(HERE/'MODEL.json').stat().st_size,
                  codebook_file_bytes=(HERE/'CODEBOOK.json').stat().st_size,
                  internal_seconds=time.perf_counter()-start,
                  limitations=['previously exposed development fixtures', 'oracle-provided donor and last-character task boundary',
                               'B is a string frame, not a certified lemma', 'not full LM BPC',
                               'only strict all-Hangul whitespace chunks', 'no matched-memory speed or power claim'])
    save('RESULT.json', result)
    for p, sha in lock['protected'].items(): assert digest(Path(p)) == sha
    print(json.dumps({k:result[k] for k in ['verdict','coverage_pass','relation_signal','glim_additional_signal','input','primary']},ensure_ascii=False))

if __name__ == '__main__':
    main()
