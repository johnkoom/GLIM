"""Conditional partition learner. Full successor atoms; fixed two-word input.

Scalar counts/probabilities are ordinary statistics, not semantic embeddings.
Two-level lookahead handles a zero-immediate-gain conditional interaction.
"""
import hashlib
import importlib.util
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('b109_canonical', ROOT/'glim_encoder.py')
enc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enc)
EOS = 0x110000
FIELDS = {'CHO': (37, 21), 'JUNG': (23, 14), 'JONG': (0, 23)}
TAU, ALPHA = 64, .5
MAX_CONDITIONS, MAX_DEPTH, MAX_LEAVES, MAX_BYTES = 256, 5, 32, 65536


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    p = HERE/name
    assert not p.exists(), str(p)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def verify():
    lock = json.loads((HERE/'LOCK.json').read_text(encoding='utf-8'))
    for item in lock['files']:
        assert sha(item['path']) == item['sha256'], item['path']


@lru_cache(maxsize=2048)
def address(word):
    if word is None:
        return None
    if word and all('가' <= c <= '힣' for c in word):
        return ('G', tuple(int(enc.encode_syllable(c), 2) for c in word))
    return ('U', tuple(ord(c) for c in word))


def literal(a):
    if a is None:
        return None
    if a[0] == 'G':
        return ''.join(enc.decode_syllable(format(v, '058b')) for v in a[1])
    return ''.join(map(chr, a[1]))


def atom(word, boundary):
    assert 0 <= boundary <= EOS and not 0xd800 <= boundary <= 0xdfff
    return (address(word), boundary)


def atom_from_json(x):
    return ((x[0][0], tuple(x[0][1])), x[1])


def input_addresses(context, source):
    return (address(context), address(source))


@lru_cache(maxsize=4096)
def field(a, edge, name, representation='TRUE'):
    if a is None or a[0] != 'G' or not a[1]:
        return None
    value = a[1][0 if edge == 'FIRST' else -1]
    if representation == 'TRUE':
        shift, width = FIELDS[name]
        return value & (((1 << width)-1) << shift)
    assert representation == 'JAMO'
    # Independent predicate evaluator, retaining the same GLIM output addresses.
    n = ord(enc.decode_syllable(format(value, '058b'))) - 0xac00
    return (n//588, n//28 % 21, n % 28)[('CHO', 'JUNG', 'JONG').index(name)]


def predicate(p, h, representation='TRUE'):
    op = p[0]
    if op == 'EXACT':
        a = h[p[1]]
        return a is not None and [a[0], list(a[1])] == p[2]
    if op == 'PRESENT':
        return h[p[1]] is not None
    if op == 'HAN':
        return h[p[1]] is not None and h[p[1]][0] == 'G'
    if op == 'LENGTH':
        a = h[p[1]]
        return a is not None and len(a[1]) <= p[2]
    if op == 'VALUE':
        v = field(h[p[1]], p[2], p[3], representation)
        return v is not None and v == p[4]
    assert op == 'RELATION'
    a = field(h[0], p[1], p[3], representation)
    b = field(h[1], p[2], p[3], representation)
    return a is not None and b is not None and a == b


def conditions(histories, kind, representation):
    base = []
    for role in range(2):
        base += [['PRESENT', role], ['HAN', role]]
        base += [['LENGTH', role, k] for k in range(1, 17)]
        freq = Counter(h[role] for h in histories if h[role] is not None)
        for a, n in sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:16]:
            base.append(['EXACT', role, [a[0], list(a[1])]])
    relations = [['RELATION', e0, e1, name] for e0 in ('FIRST', 'LAST')
                 for e1 in ('FIRST', 'LAST') for name in FIELDS]
    values = []
    for role in range(2):
        for edge in ('FIRST', 'LAST'):
            for name in FIELDS:
                freq = Counter(field(h[role], edge, name, representation) for h in histories)
                freq.pop(None, None)
                for v, n in freq.items():
                    values.append((n, ['VALUE', role, edge, name, v]))
    values.sort(key=lambda x: (-x[0], json.dumps(x[1])))
    all_p = base + (relations if kind == 'RELATIVE' else [])
    if kind in ('ABSOLUTE', 'RELATIVE'):
        all_p += [p for n, p in values]
    unique = list({json.dumps(p): p for p in all_p}.values())
    return unique[:MAX_CONDITIONS], len(unique)


def rows(raw):
    return [{'h': input_addresses(r['context'], r['source']),
             'y': atom(r['target'], r['boundary']), 'doc': r['doc']} for r in raw]


def compact_bytes(model):
    return len(json.dumps(model, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


def fit(data, parent, kind='RELATIVE', representation='TRUE'):
    assert data and all(parent(r['y'], r['h']) > 0 for r in data)
    ps, raw_n = conditions([r['h'] for r in data], kind, representation)
    yspace = sorted({r['y'] for r in data})
    lookup = {a: i for i, a in enumerate(yspace)}
    yi = [lookup[r['y']] for r in data]
    root = Counter(yi)
    totals = len(data)
    rootprob = {k: n/totals for k, n in root.items()}
    values = [[predicate(p, r['h'], representation) for r in data] for p in ps]
    rp = [parent(r['y'], r['h']) for r in data]
    node_count = 1
    trace = []
    split_evaluations = 0

    def leaf(ids):
        cs = Counter(yi[i] for i in ids)
        return {'counts': sorted(cs.items()), 'n': len(ids)}

    @lru_cache(maxsize=20000)
    def loss(ids):
        cs = Counter(yi[i] for i in ids)
        n = len(ids)
        return math.fsum(-math.log2((1-ALPHA)*rp[i] + ALPHA*(cs[yi[i]] + TAU*rootprob[yi[i]])/(n+TAU)) for i in ids)

    def split(ids, p):
        nonlocal split_evaluations
        split_evaluations += 1
        assert split_evaluations <= 100000, 'Predeclared search cap; do not retry'
        groups = (tuple(i for i in ids if not values[p][i]), tuple(i for i in ids if values[p][i]))
        return groups if min(map(len, groups)) >= 2 else None

    @lru_cache(maxsize=4096)
    def one(ids):
        best = (loss(ids), None, None)
        for pi in range(len(ps)):
            groups = split(ids, pi)
            if groups is None:
                continue
            new = math.fsum(loss(g) for g in groups)
            if new < best[0]-1e-12:
                best = (new, pi, groups)
        return best

    def depth_two(ids, depth):
        best = (loss(ids), None)
        if depth >= MAX_DEPTH:
            return best
        for pi in range(len(ps)):
            groups = split(ids, pi)
            if groups is None:
                continue
            children = [one(g) if depth+1 < MAX_DEPTH else (loss(g), None, None) for g in groups]
            new = math.fsum(c[0] for c in children)
            if new < best[0]-1e-12:
                best = (new, (pi, groups, children))
        return best

    def build(ids, depth):
        nonlocal node_count
        old = leaf(ids)
        before = loss(ids)
        after, proposal = depth_two(ids, depth)
        if proposal is None or before-after <= 1e-10:
            return old
        pi, groups, children = proposal
        added = 2 + 2*sum(c[1] is not None for c in children)
        if (node_count+added+1)//2 > MAX_LEAVES:
            return old
        node_count += added
        out = {**old, 'condition': pi, 'children': []}
        for g, (child_loss, child_pi, child_groups) in zip(groups, children):
            if child_pi is None:
                out['children'].append(build(g, depth+1) if depth+1 < MAX_DEPTH else leaf(g))
            else:
                child = {**leaf(g), 'condition': child_pi,
                         'children': [build(sub, depth+2) for sub in child_groups]}
                out['children'].append(child)
        trace.append({'depth': depth, 'condition': pi, 'rows': len(ids),
                      'loss_before': before, 'lookahead_loss': after,
                      'lookahead_gain': before-after})
        return out

    tree = build(tuple(range(len(data))), 0)
    model = {'kind': kind, 'representation': representation, 'tau': TAU, 'alpha': ALPHA,
             'atoms': yspace, 'root_counts': sorted(root.items()), 'root_n': totals,
             'conditions': ps, 'conditions_raw': raw_n, 'tree': tree, 'trace': trace,
             'limits': {'depth': MAX_DEPTH, 'leaves': MAX_LEAVES, 'conditions': MAX_CONDITIONS, 'bytes': MAX_BYTES},
             'fit_only': True, 'lookahead_depth': 2,
             'split_evaluations': split_evaluations, 'split_evaluation_cap': 100000}
    assert compact_bytes(model) <= MAX_BYTES
    return model


def route(model, h):
    node = model['tree']
    path = []
    while 'condition' in node:
        result = bool(predicate(model['conditions'][node['condition']], h, model['representation']))
        path.append(int(result))
        node = node['children'][int(result)]
    return node, path


def memory_probability(model, node, y):
    # Model JSON may turn immutable tuples into lists.
    index = {atom_from_json(a): i for i, a in enumerate(model['atoms'])}
    k = index.get(y)
    if k is None:
        return 0.
    root = dict(model['root_counts'])
    counts = dict(node['counts'])
    return (counts.get(k, 0) + model['tau']*root.get(k, 0)/model['root_n'])/(node['n']+model['tau'])


def probability(model, h, y, parent):
    if not model['root_n']:
        return parent(y, h)
    node, path = route(model, h)
    return (1-model['alpha'])*parent(y, h) + model['alpha']*memory_probability(model, node, y)


def score(model, data, parent):
    return math.fsum(-math.log2(probability(model, r['h'], r['y'], parent)) for r in data)


def root_model(model):
    return {**model, 'tree': {'counts': model['root_counts'], 'n': model['root_n']}}


def write(model, h, y):
    """Explicit update after an observation. Evaluation never calls this."""
    node, path = route(model, h)
    atoms = [atom_from_json(a) for a in model['atoms']]
    if y not in atoms:
        model['atoms'].append(y)
        atoms.append(y)
    k = atoms.index(y)
    root = Counter(dict(model['root_counts'])); root[k] += 1
    model['root_counts'] = sorted(root.items()); model['root_n'] += 1
    n = model['tree']
    for branch in [*path, None]:
        counts = Counter(dict(n['counts'])); counts[k] += 1
        n['counts'] = sorted(counts.items()); n['n'] += 1
        if branch is not None:
            n = n['children'][branch]


def prune(model, path):
    """Only subtree-to-parent pruning, never arbitrary state merging."""
    node = model['tree']
    for branch in path:
        node = node['children'][branch]
    node.pop('condition', None)
    node.pop('children', None)


def compose_fixed(model, parts):
    """Exact counts for one already-frozen tree; no learned-tree merge claim."""
    import copy
    result = copy.deepcopy(model)
    def clear(n):
        n['n'], n['counts'] = 0, []
        for child in n.get('children', []): clear(child)
    clear(result['tree']); result['root_n'], result['root_counts'] = 0, []
    for part in parts:
        for r in part: write(result, r['h'], r['y'])
    return result
