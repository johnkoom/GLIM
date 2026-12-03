"""FIT-only relation-family discovery and binary choice model."""
import collections
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = ROOT / '_glim_natural_relation_coverage_20260929'
sys.path.insert(0, str(ROOT))
from glim_encoder import encode_syllable, decompose_syllable  # noqa: E402

SEED = 20260929
MIN_ROOTS = 20
MIN_DOCS = 10
MIN_PURITY = .95
MIN_COSINE = .20
BITS_JONG_LEN_START = 5 + 16 + 4 + 10
BITS_JONG_LEN_END = BITS_JONG_LEN_START + 5


def get_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def put_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                               separators=(',', ':')), encoding='utf8')


def jong_unicode(char):
    assert '가' <= char <= '힣'
    return int((ord(char) - 0xAC00) % 28 != 0)


def jong_glim(char):
    bits = encode_syllable(char)
    assert bits is not None and len(bits) == 58
    return int(int(bits[BITS_JONG_LEN_START:BITS_JONG_LEN_END], 2) > 0)


def cosine(a, b):
    den = math.sqrt(sum(v*v for v in a.values()) * sum(v*v for v in b.values()))
    return sum(v*b.get(k, 0) for k, v in a.items()) / den if den else 0.0


def shuffled_code_map():
    p = list(range(11172))
    random.Random(SEED).shuffle(p)
    return p


def features(root, perm):
    final = root[-1]
    mapped = chr(0xAC00 + perm[ord(final)-0xAC00])
    return {
        'majority': '*',
        'root_token': root,
        'last_syllable': final,
        'unicode_jong': str(jong_unicode(final)),
        'jamo_jong': str(int(bool(decompose_syllable(final)[2]))),
        'glim58_jong': str(jong_glim(final)),
        'shuffle_jong': str(jong_glim(mapped)),
    }


def main():
    start = time.perf_counter()
    locked = get_json(A/'LOCKED_RULES.json')
    occ = get_json(A/'FIT_OCCURRENCES.json')
    candidates = {}
    for key, record in locked.items():
        u, s = json.loads(key)
        if u != '' or len(s) != 1:
            continue
        roots = set(record['roots'])
        if len(roots) < MIN_ROOTS or len(record['documents']) < MIN_DOCS:
            continue
        counts = collections.Counter(jong_glim(r[-1]) for r in roots)
        purity = max(counts.values())/len(roots)
        if purity < MIN_PURITY:
            continue
        candidates[s] = {'roots': roots, 'documents': record['documents'],
                         'class_counts': counts, 'purity': purity,
                         'class': max(counts, key=counts.get)}
    by_para = collections.defaultdict(list)
    for item in occ:
        by_para[item['paragraph_id']].append(item)
    contexts = {s: collections.Counter() for s in candidates}
    context_events = collections.Counter()
    for rows in by_para.values():
        rows.sort(key=lambda x: x['start'])
        for i, item in enumerate(rows[:-1]):
            word = item['word']
            for s, c in candidates.items():
                if word.endswith(s) and word[:-1] in c['roots']:
                    nxt = rows[i+1]['word']
                    contexts[s]['first1:' + nxt[:1]] += 1
                    contexts[s]['last1:' + nxt[-1:]] += 1
                    contexts[s]['last2:' + nxt[-2:]] += 1
                    context_events[s] += 1
    positive = sorted(s for s, c in candidates.items() if c['class'] == 1)
    negative = sorted(s for s, c in candidates.items() if c['class'] == 0)
    assert positive and negative and len(positive) <= len(negative)
    pair_scores = {(a, b): cosine(contexts[a], contexts[b])
                   for a in positive for b in negative}
    # The lexicographically first permutation wins an exact numerical tie.
    best_total, best_assign = -1.0, None
    for assigned in itertools.permutations(negative, len(positive)):
        total = sum(pair_scores[(a, b)] for a, b in zip(positive, assigned))
        if total > best_total + 1e-12:
            best_total, best_assign = total, assigned
    pairs = []
    for a, b in zip(positive, best_assign):
        if pair_scores[(a, b)] >= MIN_COSINE:
            pairs.append({'suffixes': [a, b], 'context_cosine': pair_scores[(a, b)],
                          'root_support': [len(candidates[a]['roots']),
                                           len(candidates[b]['roots'])],
                          'document_support': [len(candidates[a]['documents']),
                                               len(candidates[b]['documents'])]})
    perm = shuffled_code_map()
    assert len(set(perm)) == 11172
    model = {}
    for pair in pairs:
        a, b = pair['suffixes']
        family = a + '|' + b
        tables = {name: {} for name in features('가', perm)}
        training = []
        for label, suffix in enumerate((a, b)):
            for root in sorted(candidates[suffix]['roots']):
                training.append({'root': root, 'suffix': suffix, 'label': label})
                for name, feature in features(root, perm).items():
                    if feature not in tables[name]:
                        tables[name][feature] = [0, 0]
                    tables[name][feature][label] += 1
        model[family] = {'suffixes': [a, b], 'training': training, 'tables': tables}
    output = {
        'contract': {'min_roots': MIN_ROOTS, 'min_docs': MIN_DOCS,
                     'min_purity': MIN_PURITY, 'min_cosine': MIN_COSINE,
                     'shuffle_seed': SEED},
        'candidates': {s: {'roots': len(c['roots']),
                           'documents': len(c['documents']),
                           'class_counts': {str(k): v for k, v in c['class_counts'].items()},
                           'purity': c['purity'], 'class': c['class'],
                           'context_events': context_events[s],
                           'context_features': len(contexts[s])}
                       for s, c in sorted(candidates.items())},
        'pair_scores': {a+'|'+b: score for (a, b), score in sorted(pair_scores.items())},
        'best_assignment_total_cosine': best_total,
        'best_assignment': list(zip(positive, best_assign)),
        'pairs': pairs, 'models': model,
        'fit_occurrences': len(occ),
        'fit_wall_seconds': time.perf_counter() - start,
    }
    put_json(HERE/'FIT_MODEL.json', output)
    print(json.dumps({'candidate_count': len(candidates), 'pairs': pairs,
                      'fit_wall_seconds': output['fit_wall_seconds']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
