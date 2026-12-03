"""Raw Unicode routing and rational probability audit, not a fit replay."""
import copy
import json
import math
from collections import Counter
from fractions import Fraction
import core as c
import fixtures as f

c.verify()
models = json.loads((c.HERE/'MODELS.json').read_text(encoding='utf-8'))
fixtures = json.loads((c.HERE/'FIXTURES.json').read_text(encoding='utf-8'))
freeze = json.loads((c.HERE/'MODEL_FREEZE.json').read_text(encoding='utf-8'))
reported = json.loads((c.HERE/'RESULT.json').read_text(encoding='utf-8'))
assert c.sha(c.HERE/'MODELS.json') == freeze['model_sha256']
assert c.sha(c.HERE/'FIXTURES.json') == freeze['fixtures_sha256']

# Independently map normative codebook field fragments to Unicode jamo ordinals.
fragment = {}
for name, (shift, width) in c.FIELDS.items():
    limits = {'CHO': 19, 'JUNG': 21, 'JONG': 28}
    scale = {'CHO': 588, 'JUNG': 28, 'JONG': 1}
    fragment[name] = {int(c.enc.encode_syllable(chr(0xac00+scale[name]*v)), 2)&(((1<<width)-1)<<shift): v
                      for v in range(limits[name])}
    assert len(fragment[name]) == limits[name]
for cp in range(0xac00, 0xd7a4):
    char = chr(cp); word = c.address(char)
    assert c.literal(word) == char
    n = cp-0xac00
    expected = (n//588, n//28 % 21, n % 28)
    for k, name in enumerate(c.FIELDS):
        assert fragment[name][c.field(word, 'FIRST', name)] == expected[k]


def jamo(word, edge, field):
    if not word or not all('가' <= ch <= '힣' for ch in word): return None
    cp = ord(word[0 if edge == 'FIRST' else -1])-0xac00
    return (cp//588, cp//28 % 21, cp % 28)[('CHO', 'JUNG', 'JONG').index(field)]


def raw_predicate(p, h, representation):
    if p[0] == 'EXACT': return h[p[1]] == c.literal((p[2][0], tuple(p[2][1])))
    if p[0] == 'PRESENT': return h[p[1]] is not None
    if p[0] == 'HAN': return bool(h[p[1]]) and all('가' <= ch <= '힣' for ch in h[p[1]])
    if p[0] == 'LENGTH': return h[p[1]] is not None and len(h[p[1]]) <= p[2]
    if p[0] == 'VALUE':
        v = jamo(h[p[1]], p[2], p[3])
        test = p[4] if representation == 'JAMO' else fragment[p[3]][p[4]]
        return v is not None and v == test
    assert p[0] == 'RELATION'
    a, b = jamo(h[0], p[1], p[3]), jamo(h[1], p[2], p[3])
    return a is not None and b is not None and a == b


def raw_route(model, h):
    n = model['tree']; path = []
    while 'condition' in n:
        b = int(raw_predicate(model['conditions'][n['condition']], h, model['representation']))
        path.append(b); n = n['children'][b]
    return n, tuple(path)


def leaves(node, depth=0):
    if 'condition' not in node: return [(node, depth)]
    assert len(node['children']) == 2
    assert node['n'] == sum(ch['n'] for ch in node['children'])
    combined = Counter()
    for child in node['children']: combined.update(dict(child['counts']))
    assert combined == Counter(dict(node['counts']))
    return sum((leaves(ch, depth+1) for ch in node['children']), [])


def rational_probability(model, leaf, y):
    atom_index = {c.atom_from_json(a): i for i,a in enumerate(model['atoms'])}
    k = atom_index.get(y)
    mass = Fraction(0)
    if k is not None:
        root, own = dict(model['root_counts']), dict(leaf['counts'])
        mass = (Fraction(own.get(k, 0)) + model['tau']*Fraction(root.get(k, 0), model['root_n']))/(leaf['n']+model['tau'])
    return Fraction(1, 2)*Fraction(1, len(f.UNIVERSE)) + Fraction(1, 2)*mass


maximum_probability_error = 0.
summaries = {}
component_gains = {}
joint_root_single_gain = None
extra_h = [(None, '가'), ('고', None), ('abc', '가'), ('고', 'x1'), ('', '가'), ('고', '가나')]
for name, fs in fixtures.items():
    fit, probe = fs['FIT'], fs['PROBE']
    assert len(fit) == len(probe) == 32
    assert {r['doc'] for r in fit}.isdisjoint({r['doc'] for r in probe})
    assert {r['source'] for r in fit}.isdisjoint({r['source'] for r in probe})
    assert {(r['context'], r['source']) for r in fit}.isdisjoint({(r['context'], r['source']) for r in probe})
    summaries[name] = {}
    for key, model in models[name].items():
        ls = leaves(model['tree'])
        assert len(ls) <= c.MAX_LEAVES and max(d for _,d in ls) <= c.MAX_DEPTH
        assert len(model['conditions']) <= c.MAX_CONDITIONS
        assert model['split_evaluations'] <= 100000
        assert c.compact_bytes(model) <= c.MAX_BYTES
        root = Counter(c.atom(r['target'], r['boundary']) for r in fit)
        assert Counter({c.atom_from_json(model['atoms'][k]): n for k,n in model['root_counts']}) == root
        observed = {}
        for r in fit:
            node, path = raw_route(model, (r['context'], r['source']))
            observed.setdefault(path, Counter())[c.atom(r['target'], r['boundary'])] += 1
        for h in [(r['context'], r['source']) for r in fit+probe] + extra_h:
            node, path = raw_route(model, h)
            native_node, native_path = c.route(model, c.input_addresses(*h))
            assert tuple(native_path) == path and node['counts'] == native_node['counts']
            if path in observed:
                assert Counter({c.atom_from_json(model['atoms'][k]): n for k,n in node['counts']}) == observed[path]
            mass = Fraction(0)
            for w, boundary in f.UNIVERSE:
                y = c.atom(w, boundary); q = rational_probability(model, node, y)
                mass += q
                error = abs(float(q)-c.probability(model, c.input_addresses(*h), y, f.parent))
                maximum_probability_error = max(maximum_probability_error, error)
                assert error < 1e-14
            assert mass == 1
        # Target cannot choose route; frozen probe score uses no Write updates.
        before = json.dumps(model, sort_keys=True)
        paths = [raw_route(model, (r['context'],r['source']))[1] for r in probe]
        poison = [{**r,'target':('라' if r['target']=='다' else '다')} for r in probe]
        assert paths == [raw_route(model,(r['context'],r['source']))[1] for r in poison]
        assert json.dumps(model, sort_keys=True) == before
        # Raw per-leaf word+boundary counts compose exactly under one frozen tree.
        rebuilt = c.compose_fixed(model, [c.rows(fit[::2]), c.rows(fit[1::2])])
        assert json.dumps(rebuilt['root_counts']) == json.dumps(model['root_counts'])
        assert json.dumps(rebuilt['tree'], sort_keys=True) == json.dumps(model['tree'], sort_keys=True)
        pruned = copy.deepcopy(model); c.prune(pruned, [])
        assert pruned['tree'] == c.root_model(model)['tree']
        # Empty memory and unseen successor atom retain positive fixture parent.
        empty = copy.deepcopy(model); empty['root_n']=0
        assert c.probability(empty, c.input_addresses(None,None), c.atom('밖',c.EOS), f.parent) == f.parent(c.atom('밖',c.EOS), ())
        sums = {}
        for label, raw in [('FIT',fit),('PROBE',probe)]:
            sums[label] = math.fsum(-math.log2(float(rational_probability(model, raw_route(model,(r['context'],r['source']))[0], c.atom(r['target'],r['boundary'])))) for r in raw)
            assert abs(sums[label]-c.score(model,c.rows(raw),f.parent)) < 1e-11
            assert abs(sums[label]-reported['results'][name][key][label+'_loss']) < 1e-11
        root_leaf = {'counts':model['root_counts'],'n':model['root_n']}
        root_loss = math.fsum(-math.log2(float(rational_probability(model,root_leaf,c.atom(r['target'],r['boundary'])))) for r in probe)
        gain = root_loss-sums['PROBE']
        assert abs(gain-reported['results'][name][key]['PROBE_gain_vs_root_bits']) < 1e-11
        component_gains[(name,key)] = gain
        summaries[name][key] = {'independent_loss': sums, 'independent_probe_gain_vs_root_bits':gain,
                               'leaves':len(ls), 'max_depth':max(d for _,d in ls)}
        if name == 'CONFLICT' and key == 'RELATIVE_TRUE':
            # All allowed single root conditions have zero gain; evaluate from raw
            # characters and rational full-atom counts, without learner loss/fit.
            whole = math.fsum(-math.log2(float(rational_probability(model,root_leaf,c.atom(r['target'],r['boundary'])))) for r in fit)
            single_gains = []
            index = {c.atom_from_json(a):i for i,a in enumerate(model['atoms'])}
            for p in model['conditions']:
                groups = [[r for r in fit if raw_predicate(p,(r['context'],r['source']),model['representation']) == truth] for truth in (False,True)]
                if min(map(len,groups)) < 2: continue
                ls_value = 0.
                for group in groups:
                    counts = Counter(index[c.atom(r['target'],r['boundary'])] for r in group)
                    leaf = {'counts':sorted(counts.items()),'n':len(group)}
                    ls_value += math.fsum(-math.log2(float(rational_probability(model,leaf,c.atom(r['target'],r['boundary'])))) for r in group)
                single_gains.append(whole-ls_value)
            joint_root_single_gain = max(single_gains)
            assert abs(joint_root_single_gain) < 1e-11
            assert model['tree'].get('condition') is not None
            assert any('condition' in ch for ch in model['tree']['children'])
            assert whole-sums['FIT'] > 0
            root_trace = [t for t in model['trace'] if t['depth'] == 0]
            assert len(root_trace) == 1
            assert abs(root_trace[0]['loss_before']-whole) < 1e-11
            assert abs(root_trace[0]['lookahead_loss']-sums['FIT']) < 1e-11
            assert abs(root_trace[0]['lookahead_gain']-(whole-sums['FIT'])) < 1e-11
    true, jamo_model = models[name]['RELATIVE_TRUE'], models[name]['RELATIVE_JAMO']
    for r in fit+probe:
        h=c.input_addresses(r['context'],r['source']); y=c.atom(r['target'],r['boundary'])
        assert abs(c.probability(true,h,y,f.parent)-c.probability(jamo_model,h,y,f.parent)) < 1e-14

assert not models['NEGATIVE']['RELATIVE_TRUE']['trace']
assert c.sha(c.HERE/'MODELS.json') == freeze['model_sha256']
checks = {'positive_new_context_gain':component_gains[('POSITIVE','RELATIVE_TRUE')] > 0,
          'conflict_new_source_gain':component_gains[('CONFLICT','RELATIVE_TRUE')] > 0,
          'negative_no_splits':not models['NEGATIVE']['RELATIVE_TRUE']['trace'],
          'model_frozen_unchanged':True}
assert checks == reported['checks']
assert reported['status'] == ('PASS_SYNTHETIC_CONDITIONAL_PARTITION_SCOPE' if all(checks.values()) else 'COMPONENT_GATE_FAILED')
c.save('AUDIT.json', {'status':'PASS_RAW_UNICODE_ROUTE_AND_RATIONAL_FINITE_JOINT_SCOPE',
                      'canonical_syllables_checked':11172, 'model_arms':12,
                      'maximum_probability_error': maximum_probability_error,
                      'summaries':summaries, 'model_frozen_unchanged':True,
                      'new_source_and_input_pairs_checked':True,
                      'fixed_tree_compose_checked':True, 'sibling_prune_checked':True,
                      'target_blind_route_checked':True, 'missing_and_unregistered_atom_checked':True,
                      'component_gate_results':checks, 'component_gates_passed':all(checks.values()),
                      'CONFLICT_best_single_root_split_gain_bits':joint_root_single_gain,
                      'two_level_zero_immediate_gain_interaction_checked':True,
                      'natural_document_transfer_checked':False,
                      'learner_global_optimality_checked':False, 'whole_Unicode_R_implemented':False})
print(json.dumps({'audit':'PASS', 'maximum_probability_error':maximum_probability_error}))
