import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b64_fixed',R/'_glim_one_predicate_domains_b64_20261003/core.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old);o=old.o;prev=old.prev

def candidate(G,H,N,mask):
    if mask<0:part=np.zeros(len(G),dtype=np.int8)
    else:part=np.asarray([0]+[(mask>>(j-1))&1 for j in range(1,len(G))],dtype=np.int8)
    stats=[]
    for side in range(1 if mask<0 else 2):
        use=part==side;g=G[use].sum(axis=0);h=H[use].sum(axis=0);n=N[use].sum(axis=0)
        if mask>=0 and (int(use.sum())<2 or min(n)<64):return None
        w=np.clip(g/(h+.5),-1,1);stats.append((g,h,n,w))
    return dict(mask=mask,leaf_G=[x[0].tolist() for x in stats],leaf_H=[x[1].tolist() for x in stats],leaf_N=[x[2].tolist() for x in stats],w=[x[3].tolist() for x in stats],Q=sum(old.q(x[0],x[1],x[3]) for x in stats))

def enumerate_candidates(G,H,N):
    assert len(G)<=12;pool=[candidate(G,H,N,-1)]
    for mask in range(1,1<<max(len(G)-1,0)):
        x=candidate(G,H,N,mask)
        if x is not None:pool.append(x)
    return pool

def choose(pool,penalty):
    def score(x):return x['Q']-(penalty if x['mask']>=0 else 0.)
    best=max(pool,key=lambda x:(round(score(x),9),-x['mask']));return dict(**best,penalty_nats=penalty,score=score(best),rounded_score=round(score(best),9))

def actual_gain(b,z,t,phi,gi,x):
    leaf=np.zeros(len(gi),dtype=int) if x['mask']<0 else np.asarray([0 if j==0 else (x['mask']>>(int(j)-1))&1 for j in gi],dtype=int);v=np.asarray(x['w'])[leaf,(phi>0).astype(int)];return old.old.old.gain(b,z,t,np.ones(len(t)),v)

def compile_states(pair_states,penalties):
    out=[]
    for j,states in enumerate(pair_states):
        G=np.asarray([s['G'] for s in states],dtype=float).reshape(-1,2);H=np.asarray([s['H'] for s in states],dtype=float).reshape(-1,2);N=np.asarray([s['N'] for s in states],dtype=int).reshape(-1,2);pool=enumerate_candidates(G,H,N);out.append(dict(TRAIN_MATCHED=choose(pool,penalties[j]),TRAIN_ACCOUNTED=choose(pool,math.log(len(pool)))))
    return out

def summaries(records):
    out={}
    for par in prev.PARENTS:
        es=[e for e in records if e['parent']==par and e['support_eligible']];d=dict(supported_laws=len(es));out[par]=d
        for mode in ('TRAIN_MATCHED','TRAIN_ACCOUNTED','ORACLE_SELECTION'):
            d['median_'+mode+'_gain_per_event']=float(np.median([e['gains'][mode]/e['N'] for e in es]));d['median_'+mode+'_minus_TRUE_per_event']=float(np.median([(e['gains'][mode]-e['reference_TRUE_gain_bits'])/e['N'] for e in es]));d['median_'+mode+'_minus_PRIVATE_per_event']=float(np.median([(e['gains'][mode]-e['reference_PRIVATE_gain_bits'])/e['N'] for e in es]));d[mode+'_split_docmodels']=sum(x[mode]['mask']>=0 for e in es for x in e['folds'])
    positive=out['RECENT']['median_TRAIN_MATCHED_minus_TRUE_per_event']>0;return out,dict(TRAIN_MATCHED_above_TRUE=bool(positive)),'LIMITED_TWO_GROUP_EXPRESSIVITY' if positive else 'NO_TRAIN_EXPRESSIVITY_GAIN_IN_SCOPE'

def synthetic():
    G=np.asarray([[120,120],[-120,-120],[-120,-120],[120,120]],dtype=float);H=np.full((4,2),250.);N=np.full((4,2),1000);features=np.asarray([[0,0],[0,1],[1,0],[1,1]],dtype=np.int8);restricted=old.learn(G,H,N,features);pool=enumerate_candidates(G,H,N);best=choose(pool,restricted['search_penalty_nats']);null=choose(enumerate_candidates(np.zeros_like(G),H,N),restricted['search_penalty_nats']);assert restricted['feature']==-1 and best['mask']==3 and null['mask']==-1
    def held(x,null=False):
        scores=[]
        for j in range(4):
            leaf=0 if x['mask']<0 else 0 if j==0 else (x['mask']>>(j-1))&1;count=500 if null else 620 if j in (0,3) else 380
            for src in range(2):v=x['w'][leaf][src];den=.5*math.exp(v)+.5;scores.append((count*v-1000*math.log(den))/math.log(2))
        return math.fsum(scores)
    assert held(best)>0 and abs(held(null,True))<1e-9;return dict(restricted=restricted,TRAIN_MATCHED=best,NULL=null,matched_held_gain_bits=held(best),null_held_gain_bits=held(null,True))
