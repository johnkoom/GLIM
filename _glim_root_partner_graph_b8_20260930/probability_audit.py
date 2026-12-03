"""Post-run independent read-only probability and shuffled-control audit."""
import collections
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def features(event, feature):
    root = event['root']
    baseline = ['B|bias', 'B|len=' + str(min(len(root), 5)),
                'B|last1=' + root[-1], 'B|last2=' + root[-2:],
                'B|jong=' + str(int((ord(root[-1]) - 0xAC00) % 28 != 0)),
                'B|seen=' + ('1' if event['prior_count'] == 1 else '2+'),
                'B|pos=' + event['history']['position']]
    return baseline, list(feature['self']), list(feature['graph'])


def probability(model, keys):
    z = model['intercept'] + sum(model['weights'].get(k, 0.0) for k in sorted(keys))
    return 1.0 / (1.0 + math.exp(-z))


def main():
    source_events = read(ROOT / '_glim_relation_history_screen_b3_20260929' / 'FIT_CONTEXT_EVENTS.json')
    feature_rows = read(HERE / 'FEATURES.json')
    predictions = read(HERE / 'PREDICTIONS.json')
    models = {(m['fold'], m['arm']): m for m in read(HERE / 'MODELS.json')}
    assert len(source_events) == len(feature_rows) == len(predictions) == 3060
    assert len(models) == 15
    source = list(zip(source_events, feature_rows))
    expected = {}
    for fold in range(5):
        group = [pair for pair in source if pair[1]['fold'] == fold]
        by_doc = collections.defaultdict(list)
        for pair in group:
            by_doc[pair[0]['document_id']].append(pair)
        shifted = {}
        for doc, rows in by_doc.items():
            if len(rows) == 1:
                shifted[id(rows[0][1])] = rows[0][1]['graph']
                continue
            amount = 1 + int.from_bytes(hashlib.sha256(('B8-shuffle:' + doc).encode()).digest()[:4],
                                         'little') % (len(rows) - 1)
            for index, (_, feature) in enumerate(rows):
                shifted[id(feature)] = rows[(index + amount) % len(rows)][1]['graph']
        for event, feature in group:
            base, self_keys, graph_keys = features(event, feature)
            key = (event['document_id'], event['paragraph_id'], event['start'],
                   event['end'], event['root'], event['label'])
            assert key not in expected
            expected[key] = {
                'BASE': probability(models[(fold, 'BASE')], base),
                'SELF': probability(models[(fold, 'SELF')], base + self_keys),
                'GRAPH': probability(models[(fold, 'GRAPH')], base + self_keys + graph_keys),
                'GRAPH_SHUFFLED': probability(models[(fold, 'GRAPH')],
                                              base + self_keys + list(shifted[id(feature)]))}
    max_error = 0.0
    for row in predictions:
        key = (row['document_id'], row['paragraph_id'], row['start'], row['end'],
               row['root'], row['label'])
        assert key in expected
        for arm, answer in expected[key].items():
            max_error = max(max_error, abs(row['p'][arm] - answer))
        assert row['y'] == row['label'].startswith('R:')
    assert max_error < 1e-12
    result = dict(status='PASS', predictions_checked=len(predictions),
                  arms_checked=4, max_probability_error=max_error,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (HERE / 'PROBABILITY_AUDIT.json').open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
