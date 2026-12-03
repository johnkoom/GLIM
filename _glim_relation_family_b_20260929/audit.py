"""Independent source/selection/scoring checks for the locked B-1 diagnostic."""
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = ROOT/'_glim_natural_relation_coverage_20260929'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cos(x, y):
    numerator = sum(v*y.get(k, 0) for k, v in x.items())
    norms = math.sqrt(sum(v*v for v in x.values())*sum(v*v for v in y.values()))
    return numerator/norms if norms else 0


def main():
    lock = read(HERE/'MODEL_LOCK.json')
    model = read(HERE/'FIT_MODEL.json')
    result = read(HERE/'RESULT.json')
    rows = read(HERE/'EVAL_ROWS.json')
    for relative, expected in lock['files'].items():
        assert sha(ROOT/relative) == expected, relative
    assert [p['suffixes'] for p in model['pairs']] == lock['selected_pairs']
    fixed = read(A/'LOCKED_RULES.json')
    occ = read(A/'FIT_OCCURRENCES.json')
    candidate_roots = {}
    sides = {0: [], 1: []}
    for key, d in fixed.items():
        u, s = json.loads(key)
        if u or len(s) != 1 or len(d['roots']) < 20 or len(d['documents']) < 10:
            continue
        freq = collections.Counter(int((ord(r[-1])-0xAC00) % 28 != 0)
                                   for r in set(d['roots']))
        if max(freq.values())/len(set(d['roots'])) < .95:
            continue
        candidate_roots[s] = set(d['roots'])
        sides[freq.most_common(1)[0][0]].append(s)
    assert set(model['candidates']) == set(candidate_roots)
    by_para = collections.defaultdict(list)
    for o in occ:
        by_para[o['paragraph_id']].append(o)
    context = {s: collections.Counter() for s in candidate_roots}
    for items in by_para.values():
        items.sort(key=lambda o: o['start'])
        for x, y in zip(items, items[1:]):
            for s, rr in candidate_roots.items():
                if x['word'].endswith(s) and x['word'][:-1] in rr:
                    nw = y['word']
                    for tag, part in [('first1:', nw[:1]), ('last1:', nw[-1:]),
                                      ('last2:', nw[-2:])]:
                        context[s][tag+part] += 1
    scores = {(p,n): cos(context[p], context[n]) for p in sides[1] for n in sides[0]}
    for pair, score in model['pair_scores'].items():
        p, n = pair.split('|')
        assert math.isclose(scores[(p,n)], score, abs_tol=1e-12)
    positives, negatives = sorted(sides[1]), sorted(sides[0])
    best = max((sum(scores[(p,n)] for p,n in zip(positives, assignment)),
                tuple(assignment))
               for assignment in itertools.permutations(negatives, len(positives)))
    assert math.isclose(best[0], model['best_assignment_total_cosine'], abs_tol=1e-12)
    # There are no tied optima on this FIT set; assert rather than rely on tie order.
    assert list(zip(positives, best[1])) == [tuple(p) for p in model['best_assignment']]
    assert [p['suffixes'] for p in model['pairs']] == [list((p,n)) for p,n in zip(positives,best[1])
                                                      if scores[(p,n)] >= .20]
    fit_text = [json.loads(s)['text'] for s in
                (ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl')
                .read_text(encoding='utf8').splitlines()]
    eval_occ = read(A/'EVAL_OCCURRENCES.json')
    eval_pairs = read(A/'EVAL_PAIRS.json')
    occurrence_keys = {(x['document_id'], x['paragraph_id'], x['start'], x['end'], x['word'])
                       for x in eval_occ}
    pair_keys = {(x['document_id'], x['root'], x['v'], x['second_paragraph_id'],
                  x['second_start'], x['second_end']) for x in eval_pairs if x['u'] == ''}
    assert len(rows) == result['strict_rows']
    assert len({r['root'] for r in rows}) == result['strict_unique_roots']
    assert len({r['document_id'] for r in rows}) == result['strict_documents']
    assert len(rows) == len({(r['document_id'],r['root'],r['family'],r['suffix']) for r in rows})
    max_probability_error = 0.0
    for r in rows:
        doc, root, suffix = r['document_id'], r['root'], r['suffix']
        assert not any(root in text for text in fit_text)
        assert (doc, root, suffix, r['paragraph_id'], r['start'], r['end']) in pair_keys
        assert (doc, r['paragraph_id'], r['start'], r['end'], root+suffix) in occurrence_keys
        m = model['models'][r['family']]
        assert suffix in m['suffixes']
        for name, table in m['tables'].items():
            counts = table.get(r['features'][name], m['tables']['majority']['*'])
            p0 = (counts[0]+1)/(sum(counts)+2)
            expected = p0 if m['suffixes'][0] == suffix else 1-p0
            actual = r['scores'][name]['p_true']
            max_probability_error = max(max_probability_error, abs(actual-expected))
            assert math.isclose(expected, actual, abs_tol=1e-12)
            assert math.isclose(-math.log2(expected), r['scores'][name]['bits'], abs_tol=1e-12)
        assert r['features']['unicode_jong'] == r['features']['jamo_jong'] == r['features']['glim58_jong']
        assert r['scores']['unicode_jong']['bits'] == r['scores']['jamo_jong']['bits'] == r['scores']['glim58_jong']['bits']
    for name in result['overall']:
        expected = sum(r['scores'][name]['bits'] for r in rows)/len(rows)
        assert math.isclose(expected, result['overall'][name]['bits_per_choice'], abs_tol=1e-12)
    out = {'status': 'PASS', 'locked_files': len(lock['files']),
           'independently_recovered_candidates': len(candidate_roots),
           'independently_recovered_pairs': len(model['pairs']),
           'verified_eval_rows': len(rows),
           'max_probability_error': max_probability_error}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(
        json.dumps(out, ensure_ascii=False, sort_keys=True, indent=2), encoding='utf8')
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
