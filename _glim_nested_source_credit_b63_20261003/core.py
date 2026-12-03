import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b62_fixed',R/'_glim_pair_credit_reproducibility_b62_20261003/core.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old);prev=old.prev;o=old.o

def estimate(b,z,t,phi,group,fold,frames):
    frames=np.asarray(frames,dtype=np.uint64);allowed=np.isin(group,frames);gi=np.searchsorted(frames,group[allowed]);b,z,t,phi,fl=b[allowed],z[allowed],t[allowed],phi[allowed],fold[allowed];source=(phi>0).astype(int);states=[];records=[]
    for k in (0,1):
        train=fl==k;held=~train;address=gi[train]*2+source[train];G=np.bincount(address,weights=np.where(t[train],z[train],-b[train]),minlength=2*len(frames)).reshape(-1,2);H=np.bincount(address,weights=b[train]*z[train],minlength=2*len(frames)).reshape(-1,2);N=np.bincount(address,minlength=2*len(frames)).reshape(-1,2);private=np.clip(G/(H+.5),-1,1);shared=np.clip(G.sum(axis=0)/(H.sum(axis=0)+.5),-1,1);root=np.clip(G.sum(axis=1)/(H.sum(axis=1)+1),-1,1);pure=np.clip((G[:,1]-G[:,0])/(H.sum(axis=1)+1),-1,1);g=G.sum(axis=0);h=H.sum(axis=0);sharedroot=float(np.clip(g.sum()/(h.sum()+1),-1,1));sharedpure=float(np.clip((g[1]-g[0])/(h.sum()+1),-1,1));coeff=dict(SHARED_BOTH=shared[source[held]],PRIVATE_BOTH=private[gi[held],source[held]],SHARED_ROOT=sharedroot,SHARED_PURE=sharedpure*phi[held],PRIVATE_ROOT=root[gi[held]],PRIVATE_PURE=pure[gi[held]]*phi[held]);scores={name:old.gain(b[held],z[held],t[held],np.ones(int(held.sum())),v) for name,v in coeff.items()}
        def q(G,H,w):return float(np.sum(G*w-.5*(H+.5)*w*w))
        privateq=q(G,H,private);pqroot=q(G,H,root[:,None]*np.ones((1,2)));pqpure=q(G,H,pure[:,None]*np.asarray([-1,1]));sharedq=q(g,h,shared);sqroot=q(g,h,np.full(2,sharedroot));sqpure=q(g,h,sharedpure*np.asarray([-1,1]));assert privateq>=max(pqroot,pqpure)-1e-8 and sharedq>=max(sqroot,sqpure)-1e-8;pairs=[]
        for frame,gg,hh,nn,ww in zip(frames,G,H,N,private):pairs.append(dict(frame=int(frame),G=gg.tolist(),H=hh.tolist(),N=nn.tolist(),w=ww.tolist(),beta=float(ww.sum()/2),gamma=float((ww[1]-ww[0])/2)))
        states.append(pairs);records.append(dict(train_fold=k,held_fold=1-k,train_N=int(train.sum()),held_N=int(held.sum()),G=g.tolist(),H=h.tolist(),N=N.sum(axis=0).tolist(),w=shared.tolist(),beta=float(shared.sum()/2),gamma=float((shared[1]-shared[0])/2),shared_ROOT_v=sharedroot,shared_PURE_v=sharedpure,surrogate=dict(PRIVATE_BOTH=privateq,PRIVATE_ROOT=pqroot,PRIVATE_PURE=pqpure,SHARED_BOTH=sharedq,SHARED_ROOT=sqroot,SHARED_PURE=sqpure),gain_bits=scores))
    return dict(folds=records,pair_states=states,N=int(allowed.sum()),gains={name:sum(x['gain_bits'][name] for x in records) for name in records[0]['gain_bits']})

def summaries(records):
    out={}
    for par in prev.PARENTS:
        es=[e for e in records if e['parent']==par and e['support_eligible']];d=dict(supported_laws=len(es),supported_by_field=[sum(e['program']['field']==k for e in es) for k in range(3)],SHARED_BOTH_coefficient_count=len(es)*4,PRIVATE_BOTH_coefficient_count=sum(len(e['pair_states'][0])*4 for e in es),PRIVATE_ROOT_coefficient_count=sum(len(e['pair_states'][0])*2 for e in es));out[par]=d
        if es:
            for name in es[0]['gains']:d['median_'+name+'_gain_per_event']=float(np.median([e['gains'][name]/e['N'] for e in es]))
            for a,b in (('SHARED_BOTH','SHARED_ROOT'),('SHARED_BOTH','SHARED_PURE'),('SHARED_BOTH','PRIVATE_ROOT'),('PRIVATE_BOTH','PRIVATE_ROOT'),('PRIVATE_BOTH','PRIVATE_PURE')):d['median_'+a+'_minus_'+b+'_per_event']=float(np.median([(e['gains'][a]-e['gains'][b])/e['N'] for e in es]))
    d=out['RECENT'];a=d['median_SHARED_BOTH_gain_per_event']>0;b=d['median_SHARED_BOTH_minus_SHARED_ROOT_per_event']>0;c=d['median_SHARED_BOTH_minus_SHARED_PURE_per_event']>0;criteria=dict(SHARED_BOTH_positive=bool(a),SHARED_BOTH_above_ROOT=bool(b),SHARED_BOTH_above_PURE=bool(c));gap=d['median_SHARED_BOTH_minus_PRIVATE_ROOT_per_event']>=0;status='LIMITED_NESTED_SHARED_SOURCE' if a and b and c else 'NO_GAIN_IN_NESTED_SHARED_SOURCE_SCOPE';return out,criteria,bool(gap),status

def synthetic():
    n=1000;phi=np.tile(np.where(np.arange(n)%2==0,1.,-1.),2);fold=np.repeat(np.arange(2),n);group=np.zeros(2*n,dtype=np.uint64);ix=np.arange(2*n);base=np.full(2*n,.5);out={}
    # Each source has balanced repetition of ten outcomes, independent of the document fold.
    for name,plus,minus in (('COMMON',8,8),('PURE',8,2),('MIXED',8,6),('NULL',5,5)):
        rank=(ix//2)%10;t=(rank<np.where(phi>0,plus,minus)).astype(float);case=estimate(base,base,t,phi,group,fold,[0]);out[name]=case
    assert out['COMMON']['gains']['SHARED_BOTH']>out['COMMON']['gains']['SHARED_PURE'] and out['PURE']['gains']['SHARED_BOTH']>out['PURE']['gains']['SHARED_ROOT'];assert max(abs(v) for v in out['NULL']['gains'].values())<1e-9;return out
