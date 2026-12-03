"""Locked evaluation of two-way relation choice on raw-unseen roots."""
import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = ROOT/'_glim_natural_relation_coverage_20260929'
sys.path.insert(0, str(HERE))
from fit import features, get_json, put_json, shuffled_code_map  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_lock():
    lock = get_json(HERE/'MODEL_LOCK.json')
    for relative, expected in lock['files'].items():
        actual = sha(ROOT/relative)
        if actual != expected:
            raise RuntimeError(f'LOCK_MISMATCH {relative}')
    return lock


def posterior(table, feature, prior):
    n0, n1 = table.get(feature, prior)
    return (n0+1)/(n0+n1+2)


def summarize(rows, names, weight_field=None):
    output = {}
    for name in names:
        den = sum(r[weight_field] if weight_field else 1 for r in rows)
        if not den:
            output[name] = None
            continue
        output[name] = {
            'bits_per_choice': sum(r['scores'][name]['bits'] *
                                   (r[weight_field] if weight_field else 1)
                                   for r in rows)/den,
            'accuracy': sum(r['scores'][name]['correct'] *
                            (r[weight_field] if weight_field else 1)
                            for r in rows)/den,
        }
    return output


def main():
    start = time.perf_counter()
    lock = check_lock()
    model = get_json(HERE/'FIT_MODEL.json')
    if [p['suffixes'] for p in model['pairs']] != lock['selected_pairs']:
        raise RuntimeError('SELECTED_PAIR_MISMATCH')
    fit_paragraphs = [json.loads(line)['text'] for line in
                      (ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl')
                      .read_text(encoding='utf8').splitlines()]
    assert len({json.loads(line)['document_id'] for line in
                (ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl')
                .read_text(encoding='utf8').splitlines()}) == 51
    eval_pairs = get_json(A/'EVAL_PAIRS.json')
    eval_occ = get_json(A/'EVAL_OCCURRENCES.json')
    occ_counts = collections.Counter((o['document_id'], o['word']) for o in eval_occ)
    suffix_to_family = {}
    for family, m in model['models'].items():
        for s in m['suffixes']:
            assert s not in suffix_to_family
            suffix_to_family[s] = family
    rows_by_key = {}
    for pair in eval_pairs:
        if pair['u'] != '' or pair['v'] not in suffix_to_family:
            continue
        root, suffix, doc = pair['root'], pair['v'], pair['document_id']
        if any(root in paragraph for paragraph in fit_paragraphs):
            continue
        family = suffix_to_family[suffix]
        key = (doc, root, family, suffix)
        assert key not in rows_by_key
        assert pair['second'] == root + suffix
        count = occ_counts[(doc, root+suffix)]
        assert count >= 1
        rows_by_key[key] = {'document_id': doc, 'root': root, 'family': family,
                            'suffix': suffix, 'occurrences': count,
                            'paragraph_id': pair['second_paragraph_id'],
                            'start': pair['second_start'], 'end': pair['second_end']}
    rows = list(rows_by_key.values())
    perm = shuffled_code_map()
    names = list(features('가', perm))
    for row in rows:
        m = model['models'][row['family']]
        label = m['suffixes'].index(row['suffix'])
        feats = features(row['root'], perm)
        prior = m['tables']['majority']['*']
        scores = {}
        for name in names:
            p0 = posterior(m['tables'][name], feats[name], prior)
            p = p0 if label == 0 else 1-p0
            scores[name] = {'p_true': p, 'bits': -math.log2(p),
                            'correct': int((p0 >= .5) == (label == 0))}
        row['scores'] = scores
        row['features'] = feats
        assert row['root'] not in m['tables']['root_token']
        assert feats['unicode_jong'] == feats['jamo_jong'] == feats['glim58_jong']
    by_family = {fam: summarize([r for r in rows if r['family'] == fam], names)
                 for fam in model['models']}
    by_doc = {doc: summarize([r for r in rows if r['document_id'] == doc], names)
              for doc in sorted({r['document_id'] for r in rows})}
    key_counts = {name: sum(len(m['tables'][name]) for m in model['models'].values())
                  for name in names}
    result = {
        'scope': 'binary suffix choice with oracle family and endpoint; exposed development EVAL',
        'locked_pairs': lock['selected_pairs'],
        'fit_model_sha256': lock['files'][str((HERE/'FIT_MODEL.json').relative_to(ROOT))],
        'strict_rows': len(rows),
        'strict_unique_roots': len({r['root'] for r in rows}),
        'strict_documents': len({r['document_id'] for r in rows}),
        'strict_occurrences': sum(r['occurrences'] for r in rows),
        'label_counts': dict(collections.Counter(r['suffix'] for r in rows)),
        'overall': summarize(rows, names),
        'occurrence_weighted': summarize(rows, names, 'occurrences'),
        'by_family': by_family,
        'by_document': by_doc,
        'state_keys': key_counts,
        'serialized_model_bytes': (HERE/'FIT_MODEL.json').stat().st_size,
        'evaluation_wall_seconds': time.perf_counter()-start,
    }
    put_json(HERE/'EVAL_ROWS.json', rows)
    put_json(HERE/'RESULT.json', result)
    print(json.dumps({'strict_rows': result['strict_rows'],
                      'strict_unique_roots': result['strict_unique_roots'],
                      'strict_documents': result['strict_documents'],
                      'label_counts': result['label_counts'],
                      'overall': result['overall'],
                      'evaluation_wall_seconds': result['evaluation_wall_seconds']},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
