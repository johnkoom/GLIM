"""Fixed four-atom partition model; complete categorical outputs, frozen evaluation."""
import hashlib
import json
import math
import sys
from collections import Counter

UNIVERSE = 1112065
EOS = 0x110000
ARMS = {'POOL': (0, 0, 0, 0), 'FIRST': (0, 0, 1, 1),
        'SECOND': (0, 1, 0, 1), 'FULL': (0, 1, 2, 3)}


def partitions():
    out = []
    def visit(prefix):
        if len(prefix) == 4:
            out.append(tuple(prefix))
            return
        for v in range(max(prefix) + 2):
            visit(prefix + [v])
    visit([0])
    assert len(out) == 15
    return out


PARTITIONS = partitions()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf8')).hexdigest()


def deep(value, seen=None):
    if seen is None:
        seen = set()
    if id(value) in seen:
        return 0
    seen.add(id(value))
    n = sys.getsizeof(value)
    if isinstance(value, dict):
        n += sum(deep(k, seen) + deep(v, seen) for k, v in value.items())
    elif isinstance(value, (list, tuple, set)):
        n += sum(deep(v, seen) for v in value)
    return n


class Prior:
    def __init__(self, data):
        self.data = data
        self.counts = {int(k): v for k, v in data.get('counts', {}).items()}
        self.total = sum(self.counts.values())
        self.a0 = data['alpha0']
        self.symbols = data.get('symbols')

    def alpha(self, y):
        if self.symbols is not None:
            assert y in self.symbols
            return self.a0 / len(self.symbols)
        assert y == EOS or (0 <= y <= 0x10ffff and not 0xd800 <= y <= 0xdfff)
        return self.a0 * (self.counts.get(y, 0) + 8 / UNIVERSE) / (self.total + 8)


def collect(events):
    atoms = [Counter() for _ in range(4)]
    for a, y, _ in events:
        atoms[a][y] += 1
    return atoms


def groups(atoms, part):
    out = [Counter() for _ in range(max(part) + 1)]
    for a, counts in enumerate(atoms):
        out[part[a]].update(counts)
    return out


def evidence(blocks, prior):
    return math.fsum(math.lgamma(prior.a0) - math.lgamma(prior.a0 + sum(c.values()))
                     + math.fsum(math.lgamma(prior.alpha(y) + n)
                                 - math.lgamma(prior.alpha(y)) for y, n in c.items())
                     for c in blocks)


def fit(events, prior):
    atoms = collect(events)
    scores = [evidence(groups(atoms, p), prior) for p in PARTITIONS]
    best = 0
    for i, s in enumerate(scores):
        if s > scores[best] + 1e-10:
            best = i
    part = PARTITIONS[best]
    return dict(atoms=[dict(c) for c in atoms], selected=list(part),
                active=[dict(c) for c in groups(atoms, part)], log_evidence=scores,
                partition_prior=1/15, partition_order=[list(p) for p in PARTITIONS])


def evaluate(state, events, prior):
    arms = dict(ARMS, SELECTED=tuple(state['selected']))
    models = {k: groups(state['atoms'], p) for k, p in arms.items()}
    totals = {k: [sum(c.values()) for c in b] for k, b in models.items()}
    losses = {k: [] for k in arms}
    docs = {}
    predictions = []
    norm_error = 0.
    for name, bs in models.items():
        for c in bs:
            alpha_seen = math.fsum(prior.alpha(y) for y in c)
            tail = prior.a0 - alpha_seen
            assert tail >= -1e-12
            mass = (sum(c.values()) + alpha_seen + tail) / (sum(c.values()) + prior.a0)
            norm_error = max(norm_error, abs(mass-1))
    for a, y, doc in events:
        probs = []
        if doc not in docs:
            docs[doc] = dict(events=0, bits={k: 0. for k in arms})
        docs[doc]['events'] += 1
        for name, p in arms.items():
            b = p[a]
            q = (models[name][b].get(y, 0) + prior.alpha(y)) / (totals[name][b] + prior.a0)
            assert 0 < q <= 1
            value = -math.log2(q)
            losses[name].append(value)
            docs[doc]['bits'][name] += value
            probs.append(q)
        predictions.append(probs)
    metrics = {k: dict(bits=math.fsum(v), bits_per_event=math.fsum(v)/len(events))
               for k, v in losses.items()}
    for d in docs.values():
        d['gain_full_minus_selected_bits'] = d['bits']['FULL']-d['bits']['SELECTED']
    return dict(arms=list(arms), metrics=metrics, documents=docs,
                normalization_max_error=norm_error), predictions, models
