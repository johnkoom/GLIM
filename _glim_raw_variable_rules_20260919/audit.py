"""Independent Unicode/regex reference. Does not import run.py or its matcher."""
import ast
import hashlib
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
U = 1112065


def load(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_regex(pattern, sizes=None):
    seen = set()
    parts = ['\\A']
    for part in pattern:
        if isinstance(part,str):
            parts.append(re.escape(part))
        else:
            v = part['var']
            if v in seen:
                parts.append(f'(?P=V{v})')
            else:
                seen.add(v)
                length = str(sizes[v]) if sizes is not None else '1,6'
                parts.append(f'(?P<V{v}>[\\s\\S]{{{length}}})')
    parts.append('\\Z')
    return re.compile(''.join(parts)), len(seen)


def compile_rules(rules):
    out = []
    for r in rules:
        rx,n = make_regex(r['prefix'])
        exact = [make_regex(r['prefix'],ns)[0]
                 for ns in itertools.product(range(1,7),repeat=n)]
        out.append((rx,exact,n))
    return out


def bindings(compiled, prefix):
    quick, exact,n = compiled
    if not quick.fullmatch(prefix):
        return []
    # An independent enumeration of all variable length tuples, not just regex's first parse.
    answers = []
    for rx in exact:
        m = rx.fullmatch(prefix)
        if m:
            answers.append(tuple(m.group(f'V{i}') for i in range(n)))
    assert answers
    return answers


def outputs(rule, envs):
    cp,pl = defaultdict(float),defaultdict(float)
    target = rule['suffix'][0]['var']
    for env in envs:
        def text(v):
            return ''.join(p if isinstance(p,str) else env[v if p['var']==target else p['var']]
                           for p in rule['suffix'])
        cp[text(target)] += 1/len(envs)
        for v in range(len(env)):
            pl[text(v)] += 1/(len(env)*len(envs))
    return dict(cp),dict(pl)


def first(dist,target):
    return sum(p for s,p in dist.items() if s[0]==target)


def main():
    tr,ca,te = load('TRAIN.json'),load('CAL.json'),load('TEST.json')
    train_meta,meta = load('TRAIN_CAL_META.json'),load('TEST_META.json')
    models,preds = load('MODEL.json'),load('PREDICTIONS.json')
    lock = load('MODEL_LOCK.json')
    assert sha(HERE/'MODEL.json')==lock['model_sha256']
    assert sha(HERE/'run.py')==lock['code_sha256']
    assert sha(HERE/'TRAIN.json')==lock['train_sha256']
    assert sha(HERE/'CAL.json')==lock['cal_sha256']
    assert sha(HERE/'CONTRACT.md')==lock['contract_sha256']
    assert all(sha(ROOT/f)==h for f,h in lock['protected'].items())
    assert len(tr)==60 and len(ca)==60 and len(te)==144
    assert all(set(row)=={'id','text'} for row in tr+ca+te)
    assert [r['text'] for r in te]==[r['text'] for r in meta]
    names = []
    for split in (train_meta['train'],train_meta['cal'],meta):
        names.append({v for r in split for v in r['variables'].values()})
        assert len(names[-1])==3*len(split)
    assert all(not names[i]&names[j] for i in range(3) for j in range(i+1,3))
    assert len({r['text'] for r in tr+ca+te})==len(tr+ca+te)
    tree = ast.parse((HERE/'run.py').read_text(encoding='utf8'))
    signatures = {n.name:[a.arg for a in n.args.args] for n in tree.body if isinstance(n,ast.FunctionDef)}
    assert signatures['fit']==['docs'] and signatures['calibrate']==['rules','docs','base']
    z=Counter()
    uni=defaultdict(Counter)
    bi=defaultdict(Counter)
    for row in tr:
        s=row['text']
        z.update(s)
        for i,c in enumerate(s):
            if i: uni[s[i-1]][c]+=1
            if i>=2: bi[s[i-2:i]][c]+=1
    def base(prefix,c):
        p=(z[c]+1/U)/(sum(z.values())+1)
        if prefix:
            d=uni[prefix[-1]]
            p=(d[c]+8*p)/(sum(d.values())+8)
        if len(prefix)>=2:
            d=bi[prefix[-2:]]
            p=(d[c]+16*p)/(sum(d.values())+16)
        return p
    rules=models['TRUE']['readable']
    compiled=compile_rules(rules)
    for i,r in enumerate(rules):
        rx,_=make_regex(r['prefix']+r['suffix'])
        supports=[j for j,x in enumerate(tr) if rx.fullmatch(x['text'])]
        assert supports==r['support'], (i,'SUPPORT')
    posterior=[[1/3]*3 for _ in rules]
    events=[]
    event_error=0.
    for d,row in enumerate(ca):
        s=row['text']
        for pos,c in enumerate(s):
            prefix=s[:pos]
            for i,r in enumerate(rules):
                envs=bindings(compiled[i],prefix)
                if not envs: continue
                cp,pl=outputs(r,envs)
                b=base(prefix,c)
                ps=[.95*first(cp,c)+.05*b,.95*first(pl,c)+.05*b,b]
                un=[w*p for w,p in zip(posterior[i],ps)]
                posterior[i]=[p/sum(un) for p in un]
                events.append([d,pos,i,ps])
    for a,b in zip(events,models['TRUE']['cal_events'],strict=True):
        assert a[:3]==b[:3]
        event_error=max(event_error,max(abs(x-y) for x,y in zip(a[3],b[3])))
    weight_error=max(abs(p-w) for ps,r in zip(posterior,rules) for p,w in zip(ps,r['weights']))
    assert event_error<1e-12 and weight_error<1e-12
    maxerror=0.
    normerror=0.
    checked=0
    for item,saved in zip(meta,preds['TRUE'],strict=True):
        prefix=item['text'][:item['answer_at']]
        target=item['answer'][0]
        a=0.
        sparse=Counter()
        pool_sparse=Counter()
        words=Counter()
        pool_words=Counter()
        active=[]
        for i,r in enumerate(rules):
            envs=bindings(compiled[i],prefix)
            if not envs: continue
            cp,pl=outputs(r,envs)
            w=posterior[i]
            a+=.05*(w[0]+w[1])+w[2]
            for s,p in cp.items():
                sparse[s[0]]+=.95*w[0]*p
                words[s]+=.95*w[0]*p
            for s,p in pl.items():
                sparse[s[0]]+=.95*w[1]*p
                pool_sparse[s[0]]+=.95*p
                words[s]+=.95*w[1]*p
                pool_words[s]+=.95*p
            active.append(dict(rule=i,bindings=[list(e) for e in envs]))
        n=len(active)
        b=base(prefix,target)
        if n:
            coefficient=.5+.5*a/n
            p=coefficient*b+.5*sparse[target]/n
            pl=.525*b+.5*pool_sparse[target]/n
            normerror=max(normerror,abs(coefficient+.5*sum(sparse.values())/n-1))
            assert coefficient>=.5
        else:
            p=pl=b
        maxerror=max(maxerror,abs(p-saved['full_p']),abs(pl-saved['no_link_p']),abs(b-saved['base_p']))
        best=max(words,key=words.get) if words else ''
        poolbest=max(pool_words,key=pool_words.get) if pool_words else ''
        assert best==saved['completion'] and poolbest==saved['no_link_completion']
        assert active==[dict(rule=x['rule'],bindings=x['bindings']) for x in saved['active']]
        assert all(0<saved[k]<=1 for k in ('base_p','full_p','no_link_p'))
        for c in ('A','😀','\n',chr(0x10FFFF),chr(0x110000-1)):
            assert base(prefix,c)>0
        checked+=3
    assert maxerror<1e-12 and normerror<1e-12
    # Published renaming identity is checked from independently fitted stored models.
    for mode in ('SHUFFLE','TOKEN'):
        assert models[mode]['readable']==models['TRUE']['readable']
        assert models[mode]['cal_events']==models['TRUE']['cal_events']
        assert preds[mode]==preds['TRUE']
    # A deliberately ambiguous prefix yields two bindings, proving reference is not first-match only.
    rx=compile_rules([dict(prefix=[{'var':0},'a',{'var':1}],suffix=[{'var':0}])])[0]
    amb=bindings(rx,'xayaz')
    assert set(amb)=={('x','yaz'),('xay','z')}
    result=dict(status='PASS_INDEPENDENT_UNICODE_REGEX_AUDIT',cal_events=len(events),
                primary_probabilities_checked=checked, representation_copies_checked=2,
                max_cal_probability_error=event_error,max_posterior_error=weight_error,
                max_test_probability_error=maxerror,max_normalization_error=normerror,
                distinct_train_cal_test_names=[len(x) for x in names],
                cross_split_name_overlap=0, ambiguous_reference_bindings=len(amb),
                protected_hashes_unchanged=True)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':
    main()
