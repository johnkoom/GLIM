import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b58_fixed',R/'_glim_prequential_field_credit_b58_20261002/core.py');prev=importlib.util.module_from_spec(s);s.loader.exec_module(prev);o=prev.o

def partitions(codec):
    out={}
    for k,(name,lo,hi,size,stride) in enumerate(prev.c.old.FIELDS):
        others=[j for j in range(3) if j!=k];mask=np.uint64(((1<<(hi-lo))-1)<<lo);frame=codec.book&~mask;fold=((codec.ids[others[0]]+codec.ids[others[1]])%2).astype(np.int8)
        for value in np.unique(frame):assert len(set(map(int,fold[frame==value])))==1
        out[k]=(frame,fold)
    return out

def support(t,phi,group,fold):
    rows=[]
    for k in (0,1):
        use=fold==k;counts=[int(np.sum(use&(phi==src)&(t==target))) for src in (-1,1) for target in (1,0)];rows.append(dict(fold=k,N=int(use.sum()),distinct_pairs=len(np.unique(group[use])),cells=counts))
    eligible=all(x['N']>=512 and x['distinct_pairs']>=4 and min(x['cells'])>=32 for x in rows)
    return dict(folds=rows,eligible=bool(eligible))

def gain(b,z,t,f,v):return float(np.sum(t*f*v-np.log(z+b*np.exp(f*v)))/math.log(2))

def crossfit(b,z,t,f,fold):
    result=[]
    for k in (0,1):
        train=fold==k;held=~train;bb,zz,tt,ff=b[train],z[train],t[train],f[train];v=prev.exact(bb,zz,tt,ff);d=prev.derivative(bb,zz,tt,ff,v);kkt=abs(d) if -1<v<1 else max(d,0.) if v==-1 else max(-d,0.)
        result.append(dict(train_fold=k,held_fold=1-k,train_N=int(train.sum()),held_N=int(held.sum()),v=v,fit_objective_nats=prev.objective(bb,zz,tt,ff,v),fit_derivative=d,KKT=kkt,held_gain_bits=gain(b[held],z[held],t[held],f[held],v)))
    return dict(folds=result,cross_pair_gain_bits=sum(x['held_gain_bits'] for x in result))

def synthetic():
    n=1000;fold=np.repeat(np.arange(2),n).astype(np.int8);phi=np.tile(np.where(np.arange(n)%2==0,1.,-1.),2);target=(phi>0).astype(float);target[np.arange(2*n)%5==0]=1-target[np.arange(2*n)%5==0];b=z=np.full(2*n,.5);positive=crossfit(b,z,target,phi,fold);conflict=target.copy();conflict[fold==1]=1-conflict[fold==1];negative=crossfit(b,z,conflict,phi,fold);nulltarget=(np.arange(2*n)%4<2).astype(float);null=crossfit(b,z,nulltarget,phi,fold)
    assert positive['cross_pair_gain_bits']>0 and negative['cross_pair_gain_bits']<0 and abs(null['cross_pair_gain_bits'])<1e-9 and all(abs(x['v'])<1e-12 for x in null['folds'])
    return dict(POSITIVE=positive,NULL=null,CONFLICT=negative)

def summaries(records):
    out={}
    for par in prev.PARENTS:
        cases=[e for e in records if e['parent']==par and e['kind']=='TRUE' and e['support']['eligible']];roots={e['index']:e for e in records if e['parent']==par and e['kind']=='ROOT'};out[par]=dict(supported_rules=len(cases),supported_by_field=[sum(e['program']['field']==k for e in cases) for k in range(3)])
        if cases:
            values=[e['cross_pair_gain_bits']/e['N'] for e in cases];delta=[(e['cross_pair_gain_bits']-roots[e['index']]['cross_pair_gain_bits'])/e['N'] for e in cases];out[par].update(median_TRUE_gain_per_event=float(np.median(values)),median_TRUE_minus_ROOT_per_event=float(np.median(delta)),TRUE_positive_rules=sum(x>0 for x in values),TRUE_above_ROOT_rules=sum(x>0 for x in delta),median_TRUE_full_IN_gain_per_event=float(np.median([e['full_IN_gain_bits']/e['N'] for e in cases])))
    primary=out['RECENT'];enough=primary['supported_rules']>=16;absolute=enough and primary['median_TRUE_gain_per_event']>0;relative=enough and primary['median_TRUE_minus_ROOT_per_event']>0;status='INCONCLUSIVE_PAIR_SUPPORT' if not enough else 'LIMITED_UNSEEN_PAIR_TRANSFER' if absolute and relative else 'NO_GAIN_IN_UNSEEN_PAIR_SCOPE'
    return out,dict(sufficient_support=enough,median_TRUE_positive=bool(absolute),median_TRUE_above_ROOT=bool(relative)),status
