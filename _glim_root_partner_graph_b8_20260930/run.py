"""FIT-only causal root/partner graph information test. See CONTRACT.md."""
from __future__ import annotations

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
INPUTS = [ROOT / 'GLIM_DEFAULT_GOAL.md', ROOT / 'glim_encoder.py', FIT,
          EVENTS, HERE / 'CONTRACT.md', HERE / 'run.py', HERE / 'audit.py',
          HERE / 'watch.py']
WORD = re.compile(r'(?<![가-힣])[가-힣]{2,16}(?![가-힣])')
END = re.compile(r'[.?!]+')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def fold_of(doc):
    return hashlib.sha256(('B7-fold:' + doc).encode('utf-8')).digest()[0] % 5


def token_values(text):
    return [m.group() for m in WORD.finditer(text)]


def sentences(text):
    start = 0
    for m in END.finditer(text):
        yield start, m.end(), text[start:m.end()]
        start = m.end()
    if start < len(text):
        yield start, len(text), text[start:]


def pair(a, b):
    return (a, b) if a < b else (b, a)


def graph_features(e, doc_paragraphs, para_lookup):
    text = para_lookup[(e['document_id'], e['paragraph_id'])]
    start = e['start']
    assert text[start:e['end']] == e['word']
    assert text[start:start + len(e['root'])] == e['root']
    past = []
    for para_id, para_text in doc_paragraphs[e['document_id']]:
        if para_id == e['paragraph_id']:
            for a, b, part in sentences(para_text):
                if b <= start and END.search(para_text[b-1:b]):
                    past.append((para_id, a, b, token_values(part)))
            break
        for a, b, part in sentences(para_text):
            past.append((para_id, a, b, token_values(part)))
    else:
        raise AssertionError('MISSING_PARAGRAPH')

    current_start = 0
    for m in END.finditer(text[:start]):
        current_start = m.end()
    current_words = token_values(text[current_start:start])
    recent = []
    for word in reversed(current_words):
        if word not in recent:
            recent.append(word)
        if len(recent) == 4:
            break

    edges = collections.Counter()
    witnesses = {}
    self_sentences = 0
    for para_id, a, b, words in past:
        if e['root'] in words:
            self_sentences += 1
        seen_pairs = set()
        for i, left in enumerate(words):
            for right in words[i+1:i+9]:
                if left != right:
                    seen_pairs.add(pair(left, right))
        for edge in seen_pairs:
            edges[edge] += 1
            witnesses.setdefault(edge, [para_id, a, b])

    bound = []
    hits = 0
    trace = {}
    for word in recent:
        if word != e['root']:
            n = edges[pair(e['root'], word)]
            if n:
                bound.append(word)
                hits += n
                trace[word] = witnesses[pair(e['root'], word)]
    linked = len(bound)
    self_bucket = '0' if self_sentences == 0 else '1' if self_sentences == 1 else '2+'
    link_bucket = '0' if linked == 0 else '1' if linked == 1 else '2+'
    hits_bucket = '0' if hits == 0 else '1' if hits == 1 else '2+'
    self_f = {'S|prior_completed_sentences=' + self_bucket: 1}
    graph_f = {'G|linked_recent=' + link_bucket: 1,
               'G|edge_hits=' + hits_bucket: 1,
               'G|nearest_linked=' + str(int(bool(recent) and recent[0] in bound)): 1}
    return self_f, graph_f, dict(recent=recent, bound=bound, edge_hits=hits,
                                 self_sentences=self_sentences,
                                 completed_sentences=len(past), witnesses=trace)


def base_features(e):
    root = e['root']
    return {'B|bias': 1, 'B|len=' + str(min(len(root), 5)): 1,
            'B|last1=' + root[-1]: 1, 'B|last2=' + root[-2:]: 1,
            'B|jong=' + str(int((ord(root[-1]) - 0xAC00) % 28 != 0)): 1,
            'B|seen=' + ('1' if e['prior_count'] == 1 else '2+'): 1,
            'B|pos=' + e['history']['position']: 1}


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    q = math.exp(z)
    return q / (1 + q)


def train_model(rows, arm, fold):
    X = [(tuple(sorted(features(x, arm))), x['y']) for x in rows]
    vocab = sorted({key for keys, _ in X for key in keys})
    w = {key: 0.0 for key in vocab}
    bias = 0.0
    n = len(rows)
    for _ in range(80):
        grad = collections.defaultdict(float)
        gb = 0.0
        for keys, y in X:
            error = (sigmoid(bias + sum(w[k] for k in keys)) - y) / n
            gb += error
            for key in keys:
                grad[key] += error
        for key in vocab:
            w[key] -= .25 * (grad[key] + .01 * w[key])
        bias -= .25 * gb
    return dict(arm=arm, fold=fold, n_train=n, feature_count=len(vocab),
                weights=w, intercept=bias, gradient_steps=80, learning_rate=.25,
                l2=.01)


def features(row, arm, graph_override=None):
    out = dict(row['base'])
    if arm in ('SELF', 'GRAPH'):
        out.update(row['self'])
    if arm == 'GRAPH':
        out.update(row['graph'] if graph_override is None else graph_override)
    return out


def predict(model, feats):
    return sigmoid(model['intercept'] +
                   sum(model['weights'].get(k, 0.0) for k in sorted(feats)))


def loss(rows, arm):
    return sum(-math.log2(r['p'][arm] if r['y'] else 1 - r['p'][arm])
               for r in rows) / len(rows)


def auc(rows, arm):
    pos = [r['p'][arm] for r in rows if r['y']]
    neg = [r['p'][arm] for r in rows if not r['y']]
    if not pos or not neg:
        return None
    return sum((a > b) + .5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def main():
    assert not (HERE / 'RESULT.json').exists()
    save(HERE / 'INPUT_LOCK.json',
         {'files': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in INPUTS}})
    raw = [json.loads(line) for line in FIT.read_text(encoding='utf-8').splitlines()]
    events = load(EVENTS)
    assert len(events) == 3060 and len({r['document_id'] for r in raw}) == 51
    assert sum(len(r['text']) for r in raw) == 66248
    para_lookup = {(r['document_id'], r['paragraph_id']): r['text'] for r in raw}
    assert len(para_lookup) == len(raw)
    doc_paragraphs = collections.defaultdict(list)
    for r in raw:
        doc_paragraphs[r['document_id']].append((r['paragraph_id'], r['text']))
    data = []
    for index, e in enumerate(events):
        sf, gf, trace = graph_features(e, doc_paragraphs, para_lookup)
        data.append(dict(index=index, event=e, base=base_features(e), self=sf, graph=gf,
                         trace=trace, fold=fold_of(e['document_id']),
                         y=int(e['label'].startswith('R:'))))
    save(HERE / 'FEATURES.json',
         [{'event': {k: x['event'][k] for k in ('document_id', 'paragraph_id', 'start',
                                               'end', 'root', 'label', 'word')},
           'self': x['self'], 'graph': x['graph'], 'trace': x['trace'],
           'fold': x['fold']} for x in data])

    strict_ids = set()
    for fold in range(5):
        train_text = [r['text'] for r in raw if fold_of(r['document_id']) != fold]
        for i, x in enumerate(data):
            if x['fold'] == fold and not any(x['event']['root'] in s for s in train_text):
                strict_ids.add(i)
    strict = [data[i] for i in sorted(strict_ids)]
    active = [x for x in strict if x['trace']['bound']]
    support = dict(strict_events=len(strict), strict_rel=sum(x['y'] for x in strict),
                   strict_docs=len({x['event']['document_id'] for x in strict}),
                   graph_active_events=len(active), graph_active_rel=sum(x['y'] for x in active),
                   graph_active_docs=len({x['event']['document_id'] for x in active}))
    support_ok = (support['strict_events'] >= 500 and support['strict_rel'] >= 70 and
                  support['strict_docs'] >= 30 and support['graph_active_events'] >= 50 and
                  support['graph_active_rel'] >= 10 and support['graph_active_docs'] >= 8)
    if not support_ok:
        save(HERE / 'RESULT.json', dict(status='INCONCLUSIVE_SAMPLE',
                                       execution_status='COMPLETED_PENDING_AUDIT',
                                       sample_gate=False, support=support,
                                       model_training_executed=False))
        print(json.dumps(dict(status='INCONCLUSIVE_SAMPLE', support=support), ensure_ascii=False))
        return

    saved, models = [], []
    for fold in range(5):
        train = [x for x in data if x['fold'] != fold]
        test = [x for x in data if x['fold'] == fold]
        fitted = {}
        for arm in ('BASE', 'SELF', 'GRAPH'):
            model = train_model(train, arm, fold)
            fitted[arm] = model
            models.append(model)
        by_doc = collections.defaultdict(list)
        for x in test:
            by_doc[x['event']['document_id']].append(x)
        shuffled = {}
        shuffle_self_docs = 0
        for doc, group in by_doc.items():
            if len(group) == 1:
                shuffle_self_docs += 1
                shuffled[id(group[0])] = group[0]['graph']
                continue
            offset = 1 + int.from_bytes(hashlib.sha256(('B8-shuffle:' + doc).encode()).digest()[:4],
                                        'little') % (len(group) - 1)
            for i, x in enumerate(group):
                shuffled[id(x)] = group[(i + offset) % len(group)]['graph']
        for x in test:
            p = {arm: predict(fitted[arm], features(x, arm)) for arm in ('BASE', 'SELF', 'GRAPH')}
            p['GRAPH_SHUFFLED'] = predict(fitted['GRAPH'],
                                          features(x, 'GRAPH', shuffled[id(x)]))
            e = x['event']
            saved.append(dict(document_id=e['document_id'], paragraph_id=e['paragraph_id'],
                              start=e['start'], end=e['end'], root=e['root'], label=e['label'],
                              fold=fold, strict=(x['index'] in strict_ids), y=x['y'],
                              graph_active=bool(x['trace']['bound']), p=p))
    assert len(saved) == len(data)
    primary = [x for x in saved if x['strict']]
    by_doc = {doc: [x for x in primary if x['document_id'] == doc]
              for doc in sorted({x['document_id'] for x in primary})}
    arms = ('BASE', 'SELF', 'GRAPH', 'GRAPH_SHUFFLED')
    losses = {arm: loss(primary, arm) for arm in arms}
    areas = {arm: auc(primary, arm) for arm in arms}
    wins = sum(loss(z, 'GRAPH') < loss(z, 'SELF') for z in by_doc.values())
    gate = bool(losses['SELF'] - losses['GRAPH'] >= .01 and
                areas['GRAPH'] - areas['SELF'] >= .02 and
                wins > len(by_doc) / 2 and
                losses['GRAPH_SHUFFLED'] - losses['GRAPH'] >= .005)
    result = dict(status='LIMITED_SIGNAL' if gate else 'NO_GAIN_IN_SCOPE',
                  execution_status='COMPLETED_PENDING_AUDIT', sample_gate=True,
                  support=support, model_training_executed=True,
                  strict_logloss_bits=losses, strict_auc=areas,
                  graph_doc_wins_vs_self=wins, graph_information_signal=gate,
                  all_logloss_bits={arm: loss(saved, arm) for arm in arms},
                  rel_logloss_bits={arm: loss([x for x in primary if x['y']], arm)
                                    for arm in arms},
                  graph_active_logloss_bits={arm: loss([x for x in primary if x['graph_active']], arm)
                                             for arm in arms})
    save(HERE / 'MODELS.json', models)
    save(HERE / 'PREDICTIONS.json', saved)
    save(HERE / 'RESULT.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
