"""Causal Bayesian averaging of pooled and source-separated output trust."""
import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import hashlib,importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B117=ROOT/'_glim_node_credit_b117_20261006';B115=ROOT/'_glim_prefix_use_b115_20261006'
sp=importlib.util.spec_from_file_location('b118_base',B117/'core.py');base=importlib.util.module_from_spec(sp);sp.loader.exec_module(base)
chain=base.chain
NAMES=base.NAMES+['SUPPORT','HIER_TRUE','HIER_STATIC','HIER_TOKEN','HIER_SHUF','HIER_JAMO','FIXED_HIER_TRUE']
HIER=NAMES[11:16];KINDS=['TRUE','STATIC','TOKEN','SHUFFLE','JAMO'];REFS=[0,1,2,3,4,5,6,7,8,10,12,13,14,16]
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
    p=H/n;assert not p.exists(),str(p);b=(json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    assert len(b)<=64*1024**2;p.write_bytes(b)
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
def initialize():
    models,projected,perm,codec=base.frozen()
    support={chain.parent.immutable(k):n for k,n in load(B115/'BASE_SUPPORT.json')}
    gate=load(B115/'MODEL.json')['final_gate']['support']
    assert sha(B115/'BASE_PARENT.json')==sha(base.P/'PARENT.json')
    return models,projected,perm,codec,support,gate
def empty():return ({n:{} for n in ['JOINT_TRUE']+base.NODE_NAMES},{n:{k:{} for k in ['pool','local','branch']} for n in HIER})
def dump(books):
    first,second=books
    return {'base':{n:[[list(k),list(v)] for k,v in sorted(b.items())] for n,b in first.items()},
            'hier':{n:{mode:[[list(k),list(v)] for k,v in sorted(b.items())] for mode,b in groups.items()} for n,groups in second.items()}}
def restore(raw):
    return ({n:{tuple(k):v[:] for k,v in b} for n,b in raw['base'].items()},
            {n:{mode:{tuple(k):v[:] for k,v in b} for mode,b in groups.items()} for n,groups in raw['hier'].items()})
def node_q(book,k,r,s):
    g=base.weight(book.get(k,[0.,0.]));return (1-g)*r+g*s
def support_q(state,y,models,projected,perm,support,gate):
    b=chain.prior(projected,state,y);r=b[0]
    if not chain.active(state) or not chain.han(y):return r
    n=support.get(chain.parent.word(''.join(state[2])),0);ix=0 if n==0 else 1 if n<4 else 2 if n<16 else 3
    sy=chain.structured(models['TRUE'].get(chain.context('TRUE',state[1],perm)),y,b)
    return (1-gate[ix])*r+gate[ix]*sy
def predict(models,projected,state,y,perm,support,gate,books):
    baseline,hier=books;p,ticket=base.predict(models,projected,state,y,perm,baseline)
    p.append(support_q(state,y,models,projected,perm,support,gate));work=[]
    b=chain.prior(projected,state,y)
    if not chain.active(state) or not chain.han(y):return p+[b[0]]*6,ticket,work
    fixed_hier=None
    for name,kind in zip(HIER,KINDS):
        ctx=chain.context(kind,state[1],perm);rp,sp=base.parts(models[kind].get(ctx),y,b)
        pp=[];fixed=[];groups=hier[name]
        for key,r,s in zip(base.keys(ctx,y),rp,sp):
            root=key[1:];pool=node_q(groups['pool'],root,r,s);local=node_q(groups['local'],key,r,s)
            q=node_q(groups['branch'],root,pool,local);pp.append(q);fixed.append((pool+local)/2)
            work.extend([(name,'pool',root,r,s,pool),(name,'local',key,r,s,local),(name,'branch',root,pool,local,q)])
        p.append(b[1]*math.prod(pp))
        if name=='HIER_TRUE':fixed_hier=b[1]*math.prod(fixed)
    p.append(fixed_hier)
    assert all(0<v<=1 for v in p)
    return p,ticket,work
def observe(books,ticket,work):
    base.observe(books[0],ticket)
    for name,mode,key,r,s,q in work:base.credit(books[1][name][mode],key,r,s,q)
def score(prob,doc):
    bits=-np.log2(prob);total=bits.sum(axis=0);ids=sorted(set(map(int,doc)))
    bydoc={str(d):bits[doc==d].sum(axis=0).tolist() for d in ids};db=np.array(list(bydoc.values()))
    rng=np.random.default_rng(11802);boot=db[rng.integers(0,len(ids),size=(2000,len(ids)))].sum(axis=1)
    ci=np.quantile(boot[:,REFS].min(axis=1)-boot[:,11],[.025,.975]).tolist();gain=(total[REFS]-total[11])/len(prob)
    passed=bool(np.all(gain>=.002) and ci[0]>0)
    return {'models':NAMES,'symbols':len(prob),'bits':total.tolist(),'bpc':(total/len(prob)).tolist(),'doc_bits':bydoc,
            'reference_indices':REFS,'hier_true_vs_reference_bpc':gain.tolist(),'strongest_doc_ci':ci,'quality_gate':passed,
            'status':'LIMITED_POOL_SPLIT_DEVELOPMENT_GAIN' if passed else 'NO_GAIN_IN_POOL_SPLIT_SCOPE','independent_final_test':False}
