import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import sys,json,math,time,hashlib,gc,importlib.util
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_info
H=Path(__file__).resolve().parent;ROOT=H.parent;B103=ROOT/'_glim_frozen_joint_quality_b103_20261005';B102=ROOT/'_glim_joint_completion_b102_20261005'
s=importlib.util.spec_from_file_location('b104_frozen',B103/'core.py');u=importlib.util.module_from_spec(s);sys.modules[s.name]=u;s.loader.exec_module(u)
G=2072;STATES=126;EPS=1e-12;KINDS=('FIXED','SHARED','JOINT','PAIR_ONLY','ADDITIVE','JOINT_SHUFFLE');FIT=u.FIT

def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for n,value in lock['code'].items():assert sha(H/n)==value,n
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for e in load(B103/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    u.verify();assert all(t['num_threads']==1 for t in threadpool_info())
def dataset():
    bank=u.a.c.bank();mask=np.isin(bank['doc'],FIT)
    with np.load(u.B100/'FEATURES.npz') as z:features={n:z[n][mask] for n in ('joint','pair','sc','dc','shuffle')}
    ref=next(m for m in load(u.a.B99/'MODEL.json') if m['kind']=='GATE_FIXED');pi=np.array(ref['pi']);assert ref['dimensions']==2082 and len(pi)==2081
    NN=pi[0];GG=float(pi[9:].sum());CG=float(pi[1:9].sum());RF=pi[9:]/GG
    data=dict(valid=bank['valid'][mask,9:],hit=bank['hit'][mask,9:],base=u.a.c.lodo(bank)[mask],bd=bank['bd'][mask],copyvalid=bank['valid'][mask,1:9]@pi[1:9],copyhit=bank['hit'][mask,1:9]@pi[1:9],doc=bank['doc'][mask],pos=bank['pos'][mask],symbols=bank['symbols'][mask],noncopy=bank['noncopy'][mask],unseen=bank['unseen'][mask],features=features,RF=RF,NN=NN,GG=GG,CG=CG)
    assert np.all(~data['hit']|data['valid']) and np.all(np.isfinite(data['base']))
    data['pv']=data['valid']@RF;data['iv']=(~data['valid'])@RF;data['ph']=data['hit']@RF
    data['fallback']=NN+CG-data['copyvalid']+GG*data['iv'];assert np.all(data['fallback']>0)
    data['docindex']=np.array([FIT.index(int(d)) for d in data['doc']],dtype=np.int64)
    del bank;gc.collect();return data

def latent_rho(kind,models,d,begin,end):
    if kind=='FIXED':return np.broadcast_to(d['RF'],d['valid'][begin:end].shape)
    if kind=='SHARED':return np.broadcast_to(u.a.RHO,d['valid'][begin:end].shape)
    model=next(m for m in models if m['kind']==kind);x=np.array(model['parameters']);t=u.tau(x,kind)
    sig=d['features']['shuffle' if kind=='JOINT_SHUFFLE' else 'joint'][begin:end];keys=u.a.OPS[None,:]*125+np.minimum(sig,124)
    score=np.where(sig!=255,t[keys],0)+u.a.LOGRHO
    score-=score.max(axis=1,keepdims=True);rho=np.exp(score);rho/=rho.sum(axis=1,keepdims=True);return rho

def matched_lp(rho,d,begin,end):
    V=d['valid'][begin:end];hit=d['hit'][begin:end];pv=(rho*V).sum(axis=1);ph=(rho*hit).sum(axis=1)
    matched_hit=d['pv'][begin:end]*np.divide(ph,pv,out=np.zeros_like(ph),where=pv>0)
    match=d['copyhit'][begin:end]+d['GG']*matched_hit
    with np.errstate(divide='ignore'):lp=np.logaddexp(d['base'][begin:end]+np.log(d['fallback'][begin:end]),d['bd'][begin:end]+np.log(match))
    return lp

def credit(d,begin,end):
    V=d['valid'][begin:end];hit=d['hit'][begin:end];rho=np.broadcast_to(d['RF'],V.shape);lp=matched_lp(rho,d,begin,end)
    dd=np.exp(d['bd'][begin:end]-lp);p=d['GG']*rho*hit*dd[:,None];pg=p.sum(axis=1)
    q=np.divide(rho*V,d['pv'][begin:end,None],out=np.zeros_like(p),where=d['pv'][begin:end,None]>0)
    g=q*pg[:,None]-p
    assert np.max(abs(g.sum(axis=1)))<1e-12 and np.all(g[~V]==0)
    return g,pg,lp

def reversals(grads,counts,grouping='role'):
    total=grads.sum(axis=0);positive=(grads>EPS).sum(axis=0);negative=(grads<-EPS).sum(axis=0);calls=[];query=[];allpairs=0;querypairs=0
    pair=u.MASKS[0]
    for action in range(grads.shape[1]):
        ps=np.flatnonzero((total[action,:125]>EPS)&(positive[action,:125]>=3));ns=np.flatnonzero((total[action,:125]<-EPS)&(negative[action,:125]>=3))
        if not len(ps) or not len(ns):continue
        def entries(states):return [dict(state=int(s),gradient=float(total[action,s]),positive_docs=int(positive[action,s]),negative_docs=int(negative[action,s]),action_row_support=int(counts[:,action,s].sum())) for s in states]
        prog=u.a.b.PROGRAMS[action] if grouping=='role' else list(u.a.b.OPERATORS[action]);calls.append(dict(action=action,program=prog,positive=entries(ps),negative=entries(ns)));allpairs+=len(ps)*len(ns)
        for m in range(8):
            a=ps[pair[ps]==m];b=ns[pair[ns]==m]
            if len(a) and len(b):query.append(dict(action=action,pairmask=m,program=prog,positive=entries(a),negative=entries(b)));querypairs+=len(a)*len(b)
    return dict(role_reversal_calls=len(calls),role_state_pair_count=int(allpairs),same_pairmask_reversal_calls=len(set(q['action'] for q in query)),same_pairmask_groups=len(query),same_pairmask_state_pair_count=int(querypairs),calls=calls,query_groups=query,scope='Observed FIT gradient signs; >=3 same-sign FIT docs per state. Operator pooling combines source/donor roles; varying actual values and role frequencies may contribute. Not a fixed-value counterfactual or independent generalization')
