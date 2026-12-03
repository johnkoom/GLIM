"""B-9 causal two-root surface-marker binding selector; see CONTRACT.md."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = HERE / 'TRAIN.jsonl'
EVAL = HERE / 'EVAL.jsonl'
MARKER_FILE = ROOT / '_glim_relation_family_b_20260929' / 'MODEL_LOCK.json'
SOURCE_FILES = [ROOT / 'GLIM_DEFAULT_GOAL.md', ROOT / 'glim_encoder.py',
                HERE / 'CONTRACT.md', HERE / 'prepare.py', HERE / 'run.py',
                HERE / 'audit.py', HERE / 'watch.py', HERE / 'SELECTION.json',
                TRAIN, EVAL, MARKER_FILE]
WORD = re.compile(r'(?<![가-힣])[가-힣]{2,16}(?![가-힣])')
SENT_END = re.compile(r'[.?!]+')


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def document_rows(path):
    docs = collections.OrderedDict()
    for row in jsonl(path):
        docs.setdefault(row['document_id'], []).append(row)
    return docs


def sentence_spans(text):
    left = 0
    for match in SENT_END.finditer(text):
        yield left, match.end(), text[left:match.end()]
        left = match.end()
    if left < len(text):
        yield left, len(text), text[left:]


def tokens(text):
    return [(m.start(), m.end(), m.group()) for m in WORD.finditer(text)]


def bucket(n):
    return '1' if n <= 1 else '2' if n == 2 else '3+'


def length_bucket(n):
    return '2' if n <= 2 else '3' if n == 3 else '4+'


def candidate_matches(word, root, markers):
    return word == root or (len(word) == len(root) + 1 and
                            word.startswith(root) and word[-1] in markers)


def label(word, a, b, markers):
    matched = []
    for y, root in ((1, a), (2, b)):
        if candidate_matches(word, root, markers):
            matched.append((len(root), -y, y))
    return max(matched)[2] if matched else 0


def make_events(docs, family_by_marker):
    markers = set(family_by_marker)
    rows = []
    sentence_count = 0
    source_count = 0
    for doc, paragraphs in docs.items():
        previous = None
        seen_stems = collections.Counter()
        for paragraph in paragraphs:
            text = paragraph['text']
            pid = paragraph['paragraph_id']
            for left, right, sentence in sentence_spans(text):
                sentence_count += 1
                words = tokens(sentence)
                if previous is not None:
                    source = previous['source']
                    if source is not None:
                        source_count += 1
                        a, b = source
                        for place, (word_left, word_right, word) in enumerate(words[:3], 1):
                            y = label(word, a['root'], b['root'], markers)
                            rows.append(dict(document_id=doc, paragraph_id=pid,
                                             start=left + word_left, end=left + word_right,
                                             target=word, target_position=place, y=y,
                                             a=a, b=b,
                                             exact_source_word_copy=bool(y and word in
                                                                         (a['source_word'], b['source_word']))))
                # This completed sentence may be the source only for the following sentence.
                last = {}
                for position, (_, _, word) in enumerate(words):
                    if len(word) >= 3 and word[-1] in family_by_marker:
                        root = word[:-1]
                        if len(root) >= 2:
                            last[root] = dict(root=root, family=family_by_marker[word[-1]],
                                              marker=word[-1], source_word=word,
                                              position=position)
                for _, _, word in words:
                    stem = word[:-1] if len(word) >= 3 and word[-1] in family_by_marker else word
                    seen_stems[stem] += 1
                chosen = sorted(last.values(), key=lambda x: x['position'])[-2:]
                if len(chosen) == 2:
                    source = []
                    for item in chosen:
                        item = dict(item)
                        item['prior_count'] = seen_stems[item['root']]
                        source.append(item)
                    previous = dict(source=source)
                else:
                    previous = dict(source=None)
    return rows, dict(sentences=sentence_count, source_sentences=source_count,
                      events=len(rows), positives=sum(row['y'] != 0 for row in rows),
                      documents=len(docs))


def features(event, arm, swapped=False):
    a, b = event['a'], event['b']
    out = ['B|bias', 'B|target_pos=' + str(event['target_position']),
           'B|len_a=' + length_bucket(len(a['root'])),
           'B|len_b=' + length_bucket(len(b['root'])),
           'B|count_a=' + bucket(a['prior_count']),
           'B|count_b=' + bucket(b['prior_count'])]
    if arm == 'RECENCY':
        return out
    af, bf = (b['family'], a['family']) if swapped else (a['family'], b['family'])
    if arm == 'UNBOUND':
        out.append('U|families=' + ','.join(map(str, sorted((af, bf)))))
    elif arm == 'BOUND':
        out.extend(('D|a=' + str(af), 'D|b=' + str(bf),
                    'D|ordered=' + str(af) + ',' + str(bf)))
    else:
        raise ValueError(arm)
    return out


def softmax(scores):
    top = max(scores)
    nums = [math.exp(score - top) for score in scores]
    total = sum(nums)
    return [x / total for x in nums]


def train_model(events, arm):
    keys = [features(e, arm) for e in events]
    vocab = sorted({key for row in keys for key in row})
    index = {key: i for i, key in enumerate(vocab)}
    data = [(tuple(index[key] for key in row), e['y']) for e, row in zip(events, keys)]
    n = len(data)
    assert n > 0
    weights = [[0.0, 0.0, 0.0] for _ in vocab]
    biases = [0.0, 0.0, 0.0]
    for _ in range(80):
        grads = [[0.0, 0.0, 0.0] for _ in vocab]
        bg = [0.0, 0.0, 0.0]
        for row, y in data:
            scores = list(biases)
            for j in row:
                w = weights[j]
                scores[0] += w[0]
                scores[1] += w[1]
                scores[2] += w[2]
            p = softmax(scores)
            error = [p[k] - int(k == y) for k in range(3)]
            for k in range(3):
                bg[k] += error[k]
            for j in row:
                g = grads[j]
                g[0] += error[0]
                g[1] += error[1]
                g[2] += error[2]
        inv_n = 1 / n
        for k in range(3):
            biases[k] -= .25 * bg[k] * inv_n
        for j, w in enumerate(weights):
            for k in range(3):
                w[k] -= .25 * (grads[j][k] * inv_n + .01 * w[k])
    return dict(arm=arm, n_train=n, feature_count=len(vocab),
                intercept=biases, weights=dict(zip(vocab, weights)),
                gradient_steps=80, learning_rate=.25, l2=.01)


def predict(model, feature_keys):
    scores = list(model['intercept'])
    weights = model['weights']
    for key in feature_keys:
        w = weights.get(key)
        if w is not None:
            scores[0] += w[0]
            scores[1] += w[1]
            scores[2] += w[2]
    return softmax(scores)


def loss(rows, arm):
    return sum(-math.log2(row['p'][arm][row['y']]) for row in rows) / len(rows)


def conditional_loss(rows, arm):
    positive = [row for row in rows if row['y']]
    return sum(-math.log2(row['p'][arm][row['y']] /
                          (row['p'][arm][1] + row['p'][arm][2]))
               for row in positive) / len(positive)


def main():
    assert not (HERE / 'RESULT.json').exists()
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in SOURCE_FILES}
    save(HERE / 'INPUT_LOCK.json', dict(files=files))
    pairs = load(MARKER_FILE)['selected_pairs']
    assert pairs == [['과', '와'], ['은', '는'], ['을', '를'], ['이', '가']]
    family_by_marker = {marker: i for i, pair in enumerate(pairs) for marker in pair}
    train_docs = document_rows(TRAIN)
    train_events, train_stats = make_events(train_docs, family_by_marker)
    assert len(train_docs) == load(HERE / 'SELECTION.json')['train']['document_count']
    assert len(train_events) <= 100000 and len(train_events) >= 100
    save(HERE / 'TRAIN_EVENTS.json', train_events)
    models = {arm: train_model(train_events, arm)
              for arm in ('RECENCY', 'UNBOUND', 'BOUND')}
    save(HERE / 'MODELS.json', models)
    save(HERE / 'MODEL_LOCK.json', dict(
        input_lock_sha256=hashlib.sha256((HERE / 'INPUT_LOCK.json').read_bytes()).hexdigest(),
        train_events_sha256=hashlib.sha256((HERE / 'TRAIN_EVENTS.json').read_bytes()).hexdigest(),
        models_sha256=hashlib.sha256((HERE / 'MODELS.json').read_bytes()).hexdigest(),
        model_trained_before_eval_read=True))

    eval_docs = document_rows(EVAL)
    eval_events, eval_stats = make_events(eval_docs, family_by_marker)
    train_text = ''.join(row['text'] for rows in train_docs.values() for row in rows)
    predictions = []
    for event in eval_events:
        strict = event['a']['root'] not in train_text and event['b']['root'] not in train_text
        p = {arm: predict(models[arm], features(event, arm))
             for arm in ('RECENCY', 'UNBOUND', 'BOUND')}
        p['SWAPPED'] = predict(models['BOUND'], features(event, 'BOUND', swapped=True))
        assert all(abs(sum(value) - 1) < 1e-12 and all(x > 0 for x in value)
                   for value in p.values())
        predictions.append(dict(event=event, strict=strict, p=p))
    save(HERE / 'EVAL_EVENTS.json', eval_events)
    save(HERE / 'PREDICTIONS.json', predictions)
    primary = [dict(**r['event'], p=r['p']) for r in predictions if r['strict']]
    positive = [r for r in primary if r['y']]
    positive_docs = sorted({r['document_id'] for r in positive})
    sample = len(primary) >= 500 and len(positive) >= 50 and len(positive_docs) >= 20
    result = dict(train=train_stats, eval=eval_stats, strict_events=len(primary),
                  strict_positive=len(positive), strict_positive_docs=len(positive_docs),
                  sample_gate=sample, strict_labels=collections.Counter(r['y'] for r in primary),
                  strict_exact_source_word_copy=sum(r['exact_source_word_copy'] for r in positive),
                  model_feature_counts={a: m['feature_count'] for a, m in models.items()},
                  execution_status='COMPLETED_PENDING_AUDIT')
    if primary and positive:
        arms = ('RECENCY', 'UNBOUND', 'BOUND', 'SWAPPED')
        result['strict_loss_bits'] = {arm: loss(primary, arm) for arm in arms}
        result['strict_positive_loss_bits'] = {arm: loss(positive, arm) for arm in arms}
        result['strict_positive_conditional_bits'] = {
            arm: conditional_loss(primary, arm) for arm in arms}
        by_doc = {doc: [r for r in positive if r['document_id'] == doc]
                  for doc in positive_docs}
        wins = sum(conditional_loss(rows, 'BOUND') < conditional_loss(rows, 'UNBOUND')
                   for rows in by_doc.values())
        result['positive_document_wins_vs_unbound'] = wins
        gate = bool(sample and
                    result['strict_loss_bits']['RECENCY'] - result['strict_loss_bits']['BOUND'] >= .01 and
                    result['strict_loss_bits']['UNBOUND'] - result['strict_loss_bits']['BOUND'] >= .005 and
                    result['strict_loss_bits']['SWAPPED'] - result['strict_loss_bits']['BOUND'] >= .005 and
                    result['strict_positive_conditional_bits']['UNBOUND'] -
                    result['strict_positive_conditional_bits']['BOUND'] >= .03 and
                    wins > len(positive_docs) / 2)
        result['role_binding_signal'] = gate
    else:
        result['role_binding_signal'] = False
    result['status'] = ('INCONCLUSIVE_SAMPLE' if not sample else
                        'LIMITED_SIGNAL' if result['role_binding_signal'] else 'NO_GAIN_IN_SCOPE')
    save(HERE / 'RESULT.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
