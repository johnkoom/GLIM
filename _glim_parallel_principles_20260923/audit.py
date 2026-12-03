"""Independent sequential predictive audit. Does not import the fitted model."""
import hashlib
import importlib.util
import itertools
import json
import math
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT/'_glim_context_routes_20260919'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def scan(records, keep_all=False):
    out = []
    for r in records:
        xs = [-2,-1] + list(map(ord, r['text'])) + [0x110000]
        for i in range(2, len(xs)):
            if keep_all or (0xac00 <= xs[i-2] < 0xd7a4 and 0xac00 <= xs[i-1] < 0xd7a4):
                out.append([xs[i-2],xs[i-1],xs[i],r['document_id']])
    return out


def main():
    started = time.perf_counter()
    for p, expected in read(HERE/'LOCK.json')['sha256'].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == expected, p
    # Syntax checks here are included in the watched CPU budget.
    for name in ('model.py','run.py','audit.py','watch.py'):
        compile((HERE/name).read_text('utf8'), str(HERE/name), 'exec')
    lock = read(SOURCE/'MODEL_LOCK.json')
    raw = read(HERE/'RAW_FIXTURES.json')
    result = read(HERE/'RESULT.json')
    prov = read(HERE/'PROVENANCE.json')
    data = [json.loads(line) for line in (SOURCE/'FIT.jsonl').read_text('utf8').splitlines()]
    rank = {d:i for i,d in enumerate(lock['warm_documents'])}
    warm = sorted((r for r in data if r['document_id'] in rank),key=lambda r:rank[r['document_id']])
    prior_rows = [r for r in warm if rank[r['document_id']] < 13]
    train_rows = [r for r in warm if rank[r['document_id']] >= 13]
    test_rows = [json.loads(line) for line in (SOURCE/'TEST.jsonl').read_text('utf8').splitlines()]
    assert scan(train_rows) == raw['NATURAL']['fit']
    assert scan(test_rows) == raw['NATURAL']['test']
    pc = Counter(e[2] for e in scan(prior_rows, True))
    assert dict(pc) == {int(k):v for k,v in raw['NATURAL']['prior']['counts'].items()}
    assert sum(pc.values()) == prov['prior_all_events']
    assert len(prov['prior_documents']) == len(prov['fit_documents']) == 13
    assert len(prov['test_documents']) == 17
    pp = []
    for p in itertools.product(range(4),repeat=4):
        if p[0] == 0 and all(p[i] <= 1+max(p[:i]) for i in range(1,4)):
            pp.append(p)
    assert len(pp) == 15
    spec = importlib.util.spec_from_file_location('audit_encoder', ROOT/'glim_encoder.py')
    enc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)
    bits = {i:enc.encode_syllable(chr(i)) for i in range(0xac00,0xd7a4)}
    shuffle_bits = {int(k):format(v,'058b') for k,v in lock['shuffle_codes'].items()}
    part_counts = Counter(max(p)+1 for p in pp)
    assert part_counts == {1:1,2:7,3:6,4:1}
    summary = {}
    for name, outcome in result['variants'].items():
        state = read(HERE/(name+'_STATE.json'))
        case, rep = state['case'],state['representation']
        book = shuffle_bits if rep == 'SHUFFLE' else bits
        fixture = raw[case]
        def atom(u,v):
            return (2 if book[u][47] == '1' else 0) + (1 if book[v][42] == '1' else 0)
        train = [(atom(u,v),y,d) for u,v,y,d in fixture['fit']]
        test = [(atom(u,v),y,d) for u,v,y,d in fixture['test']]
        pd = fixture['prior']
        a0 = pd['alpha0']
        cnt = {int(k):v for k,v in pd.get('counts',{}).items()}
        nprior = sum(cnt.values())
        def alpha(y):
            if 'symbols' in pd:
                assert y in pd['symbols']
                return .5
            assert y == 0x110000 or (0<=y<0x110000 and not 0xd800<=y<=0xdfff)
            return 32*(cnt.get(y,0)+8/1112065)/(nprior+8)
        independent = []
        all_blocks = []
        for p in pp:
            cs = [Counter() for _ in range(max(p)+1)]
            ns = [0 for _ in cs]
            logs = []
            for a,y,_ in train:
                g = p[a]
                logs.append(math.log((cs[g][y]+alpha(y))/(ns[g]+a0)))
                cs[g][y] += 1
                ns[g] += 1
            independent.append(math.fsum(logs))
            all_blocks.append(cs)
        err = max(abs(x-y) for x,y in zip(independent,state['log_evidence']))
        assert err <= (1e-8 if case=='NATURAL' else 1e-9), (name,err)
        assert state['partition_order'] == [list(p) for p in pp]
        chosen = 0
        for i in range(1,len(pp)):
            if independent[i] > independent[chosen]+1e-10:
                chosen = i
        assert list(pp[chosen]) == state['selected']
        atoms = [Counter() for _ in range(4)]
        shards = [[Counter() for _ in range(4)] for _ in range(2)]
        for i,(a,y,_) in enumerate(train):
            atoms[a][y] += 1
            shards[i%2][a][y] += 1
        for a in range(4):
            assert atoms[a] == {int(k):v for k,v in state['atoms'][a].items()}
            assert atoms[a] == shards[0][a]+shards[1][a]
        assert [dict(c) for c in all_blocks[chosen]] == [
            {int(k):v for k,v in c.items()} for c in state['active']]
        arms = [(0,0,0,0),(0,0,1,1),(0,1,0,1),(0,1,2,3),pp[chosen]]
        predicted = read(HERE/(name+'_PREDICTIONS.json'))
        assert len(predicted) == len(test)
        max_prob_error = 0.
        norm_error = 0.
        losses = [[] for _ in arms]
        docloss = {}
        for arm_idx,p in enumerate(arms):
            cs = all_blocks[pp.index(p)]
            ns = [sum(c.values()) for c in cs]
            # Enumerate all nonuniform prior or empirical support, plus the exact uniform tail.
            for c,n in zip(cs,ns):
                support = set(c)|set(cnt) if case=='NATURAL' else set(pd['symbols'])
                mass = math.fsum((c[y]+alpha(y))/(n+a0) for y in support)
                if case=='NATURAL':
                    mass += (1112065-len(support))*32*(8/1112065)/(nprior+8)/(n+a0)
                norm_error = max(norm_error,abs(mass-1))
            for i,(a,y,doc) in enumerate(test):
                g = p[a]
                q = (cs[g][y]+alpha(y))/(ns[g]+a0)
                max_prob_error = max(max_prob_error,abs(q-predicted[i][arm_idx]))
                losses[arm_idx].append(-math.log2(q))
                if doc not in docloss:docloss[doc]=[0.]*5
                docloss[doc][arm_idx] += -math.log2(q)
        assert max_prob_error <= 1e-12 and norm_error <= 1e-12
        for i,arm in enumerate(outcome['arms']):
            assert abs(math.fsum(losses[i])-outcome['metrics'][arm]['bits']) < 1e-8
        for doc, ls in docloss.items():
            assert max(abs(ls[i]-outcome['documents'][doc]['bits'][k])
                       for i,k in enumerate(outcome['arms'])) < 1e-8
        base_state = {k:state[k] for k in ('atoms','selected','active','log_evidence','partition_prior','partition_order')}
        # Main's digest was taken before JSON changed integer counter keys to strings.
        base_state['atoms'] = [{int(k):v for k,v in c.items()} for c in base_state['atoms']]
        base_state['active'] = [{int(k):v for k,v in c.items()} for c in base_state['active']]
        h = hashlib.sha256(json.dumps(base_state,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        assert h == state['frozen_before_sha256'] == state['frozen_after_sha256']
        if case != 'NATURAL':
            expect = {'SAME':(0,0,0,0),'CROSS':(0,1,1,0),'SEPARATE':(0,1,2,3)}[case]
            assert pp[chosen] == expect
            assert outcome['cross_gain_gate']
            for a,c in enumerate(atoms):
                assert sum(c.values()) == 320
                label = 0 if case=='SAME' else (int(a in (1,2)) if case=='CROSS' else a)
                assert [c[y] for y in map(ord,'가나다라')] == [224 if j==label else 32 for j in range(4)]
        else:
            gate = (max(pp[chosen])<3 and (math.fsum(losses[3])-math.fsum(losses[4]))/len(test)>=.01
                    and sum(v[3]-v[4]>1e-10 for v in docloss.values())>=9)
            assert outcome['sharing_signal_gate'] == gate
        summary[name] = dict(status='PASS',selected=state['selected'],evidence_max_error=err,
                             probability_max_error=max_prob_error,normalization_max_error=norm_error,
                             sequential_training_events=len(train)*15,
                             checked_evaluation_probabilities=len(test)*5,shard_counts_exact=True,
                             frozen_state_hash_exact=True)
    for case in raw:
        assert read(HERE/(case+'_TRUE_PREDICTIONS.json')) == read(HERE/(case+'_TOKEN_INFO_PREDICTIONS.json'))
    precheck = read(HERE/'A_FINITE_PRECHECK.json')
    vowels = [bits[0xac00+28*j][21:35] for j in range(21)]
    pos = 57-precheck['deleted_absolute_bit']-21
    before = [[x==y for y in vowels] for x in vowels]
    dropped = [s[:pos]+s[pos+1:] for s in vowels]
    after = [[x==y for y in dropped] for x in dropped]
    assert before == after and not precheck['changed_equality_pairs']
    output = dict(status='PASS',independent_model_imported=False,variants=summary,
                  source_parser_exact=True,prior_split_exact=True,a_mask_redundancy_confirmed=True,
                  partition_count_by_blocks=dict(part_counts),seconds=time.perf_counter()-started)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:
        json.dump(output,f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(status='PASS',variants=len(summary),seconds=output['seconds'],
                         max_evidence_error=max(v['evidence_max_error'] for v in summary.values()))))


if __name__ == '__main__':
    main()
