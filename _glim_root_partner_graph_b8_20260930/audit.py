"""Independent source-order and score check for B-8 artifacts."""
import collections
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIT = ROOT / '_glim_relation_replication_20260912' / 'TRAIN.jsonl'
EVENTS = ROOT / '_glim_relation_history_screen_b3_20260929' / 'FIT_CONTEXT_EVENTS.json'
TOKEN = re.compile(r'(?<![가-힣])[가-힣]{2,16}(?![가-힣])')


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def split_sentences(text):
    previous = 0
    for boundary in re.finditer(r'[.?!]+', text):
        yield previous, boundary.end(), text[previous:boundary.end()], True
        previous = boundary.end()
    if previous < len(text):
        yield previous, len(text), text[previous:], False


def independent_feature(event, paragraphs):
    doc, pid, pos, root = (event[k] for k in ('document_id', 'paragraph_id', 'start', 'root'))
    previous_sentences = []
    current = None
    for qid, source in paragraphs[doc]:
        if qid != pid:
            for start, end, phrase, _ in split_sentences(source):
                previous_sentences.append((qid, start, end,
                                           TOKEN.findall(phrase)))
            continue
        current = source
        for start, end, phrase, terminated in split_sentences(source):
            if terminated and end <= pos:
                previous_sentences.append((qid, start, end, TOKEN.findall(phrase)))
        break
    assert current is not None
    assert current[pos:event['end']] == event['word']
    sentence_start = 0
    for mark in re.finditer(r'[.?!]+', current[:pos]):
        sentence_start = mark.end()
    recent = []
    for token in TOKEN.findall(current[sentence_start:pos])[::-1]:
        if token not in recent:
            recent.append(token)
        if len(recent) >= 4:
            break

    counts = collections.Counter()
    witnesses = {}
    self_count = 0
    for qid, a, b, words in previous_sentences:
        self_count += root in words
        pairs = set()
        for i in range(len(words)):
            for j in range(i + 1, min(i + 9, len(words))):
                if words[i] != words[j]:
                    pairs.add(frozenset((words[i], words[j])))
        for key in pairs:
            counts[key] += 1
            witnesses.setdefault(key, [qid, a, b])
    bound = []
    total = 0
    trace = {}
    for token in recent:
        key = frozenset((token, root))
        if token != root and counts[key]:
            bound.append(token)
            total += counts[key]
            trace[token] = witnesses[key]
    return dict(recent=recent, bound=bound, edge_hits=total,
                self_sentences=self_count,
                completed_sentences=len(previous_sentences), witnesses=trace)


def loss(rows, arm):
    return sum(-math.log2(row['p'][arm] if row['y'] else 1-row['p'][arm])
               for row in rows) / len(rows)


def auc(rows, arm):
    positives = [r['p'][arm] for r in rows if r['y']]
    negatives = [r['p'][arm] for r in rows if not r['y']]
    return sum((p > n) + .5 * (p == n) for p in positives for n in negatives) / (
        len(positives) * len(negatives))


def main():
    lock = read(HERE / 'INPUT_LOCK.json')['files']
    for name, expected in lock.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert actual == expected, name
    rows = [json.loads(s) for s in FIT.read_text(encoding='utf8').splitlines()]
    events = read(EVENTS)
    feature_rows = read(HERE / 'FEATURES.json')
    assert len(events) == len(feature_rows) == 3060
    documents = collections.defaultdict(list)
    for row in rows:
        documents[row['document_id']].append((row['paragraph_id'], row['text']))
    checked = 0
    for e, f in zip(events, feature_rows):
        assert all(e[k] == f['event'][k] for k in ('document_id', 'paragraph_id',
                                                  'start', 'end', 'root', 'label', 'word'))
        expected = independent_feature(e, documents)
        assert all(expected[k] == f['trace'][k] for k in ('recent', 'bound', 'edge_hits',
                                                         'self_sentences', 'completed_sentences'))
        # A witness may be any sentence containing the edge; assert it precedes the query.
        for word, witness in f['trace']['witnesses'].items():
            assert word in expected['bound']
            pid, a, b = witness
            current_index = next(i for i, (q, _) in enumerate(documents[e['document_id']])
                                 if q == e['paragraph_id'])
            prior_index = next(i for i, (q, _) in enumerate(documents[e['document_id']])
                               if q == pid)
            assert prior_index < current_index or (prior_index == current_index and b <= e['start'])
        checked += 1
    result = read(HERE / 'RESULT.json')
    primary_features = [f for f in feature_rows if not any(
        f['event']['root'] in row['text'] for row in rows
        if hashlib.sha256(('B7-fold:' + row['document_id']).encode()).digest()[0] % 5
        != f['fold'])]
    support = dict(strict_events=len(primary_features),
                   strict_rel=sum(f['event']['label'].startswith('R:') for f in primary_features),
                   strict_docs=len({f['event']['document_id'] for f in primary_features}),
                   graph_active_events=sum(bool(f['trace']['bound']) for f in primary_features),
                   graph_active_rel=sum(bool(f['trace']['bound']) and
                                        f['event']['label'].startswith('R:') for f in primary_features),
                   graph_active_docs=len({f['event']['document_id'] for f in primary_features
                                          if f['trace']['bound']}))
    assert support == result['support']
    if result['model_training_executed']:
        predictions = read(HERE / 'PREDICTIONS.json')
        assert len(predictions) == len(events)
        primary = [p for p in predictions if p['strict']]
        assert len(primary) == len(primary_features)
        for arm in ('BASE', 'SELF', 'GRAPH', 'GRAPH_SHUFFLED'):
            assert abs(loss(primary, arm) - result['strict_logloss_bits'][arm]) < 1e-12
            assert abs(auc(primary, arm) - result['strict_auc'][arm]) < 1e-12
        assert abs(result['strict_logloss_bits']['BASE'] - .572276) < .000002
    out = dict(status='PASS', source_graph_features_checked=checked,
               support_recomputed=support, scores_recomputed=result['model_training_executed'])
    with (HERE / 'INDEPENDENT_AUDIT.json').open('x', encoding='utf8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
