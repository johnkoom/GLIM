import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b58_fixed',R/'_glim_prequential_field_credit_b58_20261002/core.py');prev=importlib.util.module_from_spec(s);s.loader.exec_module(prev);o=prev.o

def support(t,phi,group,fold,docs):
    out=[]
    for g in np.unique(group):
        fs=[]
        for k in (0,1):
            use=(group==g)&(fold==k);cells=[int(np.sum(use&(phi==src)&(t==target))) for src in (-1,1) for target in (1,0)];fs.append(dict(fold=k,N=int(use.sum()),docs=len(np.unique(docs[use])),cells=cells))
        out.append(dict(frame=int(g),folds=fs,eligible=bool(all(x['N']>=64 and x['docs']>=2 and min(x['cells'])>=4 for x in fs))))
    eligible=[g for g in out if g['eligible']];n=sum(x['N'] for g in eligible for x in g['folds']);return dict(groups=out,supported_pairs=len(eligible),supported_N=n,eligible=bool(len(eligible)>=4 and n>=1024))

def gain(b,z,t,f,v):return float(np.sum(t*f*v-np.log(z+b*np.exp(f*v)))/math.log(2))

def estimate(b,z,t,f,group,fold,frames):
    frames=np.asarray(frames,dtype=np.uint64);allowed=np.isin(group,frames);gi=np.searchsorted(frames,group[allowed]);bb,zz,tt,ff,fl=b[allowed],z[allowed],t[allowed],f[allowed],fold[allowed];records=[];states=[]
    for k in (0,1):
        train=fl==k;held=~train;G=np.bincount(gi[train],weights=ff[train]*np.where(tt[train],zz[train],-bb[train]),minlength=len(frames));H=np.bincount(gi[train],weights=ff[train]**2*bb[train]*zz[train],minlength=len(frames));N=np.bincount(gi[train],minlength=len(frames));private=np.clip(G/(H+1),-1,1);shared=float(np.clip(G.sum()/(H.sum()+1),-1,1));rotated=np.roll(private,1);scores={name:gain(bb[held],zz[held],tt[held],ff[held],v) for name,v in (('PRIVATE',private[gi[held]]),('SHARED',shared),('ROTATE',rotated[gi[held]]))};states.append([dict(frame=int(g),G=float(gg),H=float(hh),N=int(nn),v=float(v)) for g,gg,hh,nn,v in zip(frames,G,H,N,private)]);records.append(dict(train_fold=k,held_fold=1-k,train_N=int(train.sum()),held_N=int(held.sum()),shared_v=shared,gain_bits=scores))
    return dict(folds=records,pair_states=states,N=int(allowed.sum()),gains={name:sum(x['gain_bits'][name] for x in records) for name in ('PRIVATE','SHARED','ROTATE')})

def summaries(records):
    out={}
    for par in prev.PARENTS:
        out[par]={}
        for kind in ('ROOT','TRUE'):
            es=[e for e in records if e['parent']==par and e['kind']==kind and e['support_eligible']];d=dict(supported_laws=len(es),supported_by_field=[sum(e['program']['field']==k for e in es) for k in range(3)],private_coefficient_count=sum(2*len(e['pair_states'][0]) for e in es),shared_coefficient_count=2*len(es));out[par][kind]=d
            if es:
                for name in ('PRIVATE','SHARED','ROTATE'):d['median_'+name+'_gain_per_event']=float(np.median([e['gains'][name]/e['N'] for e in es]))
                for name in ('SHARED','ROTATE'):d['median_PRIVATE_minus_'+name+'_per_event']=float(np.median([(e['gains']['PRIVATE']-e['gains'][name])/e['N'] for e in es]))
                d['PRIVATE_positive_laws']=sum(e['gains']['PRIVATE']>0 for e in es)
    d=out['RECENT']['TRUE'];enough=d['supported_laws']>=16;a=enough and d['median_PRIVATE_gain_per_event']>0;b=enough and d['median_PRIVATE_minus_SHARED_per_event']>0;c=enough and d['median_PRIVATE_minus_ROTATE_per_event']>0;criteria=dict(sufficient_support=enough,PRIVATE_positive=bool(a),PRIVATE_above_SHARED=bool(b),PRIVATE_above_ROTATE=bool(c));status='INCONCLUSIVE_PAIR_DOCUMENT_SUPPORT' if not enough else 'LIMITED_PERSISTENT_PAIR_CREDIT' if a and b and c else 'NO_PERSISTENT_PAIR_GAIN_IN_SCOPE';return out,criteria,status

def synthetic():
    n=1000;group=np.tile(np.repeat(np.arange(2),n),2).astype(np.uint64);fold=np.repeat(np.arange(2),2*n);phi=np.tile(np.where(np.arange(n)%2==0,1.,-1.),4);t=(phi>0).astype(float);t[group==1]=1-t[group==1];t[np.arange(4*n)%5==0]=1-t[np.arange(4*n)%5==0];b=z=np.full(4*n,.5);hetero=estimate(b,z,t,phi,group,fold,[0,1]);null=estimate(b,z,(np.arange(4*n)%4<2).astype(float),phi,group,fold,[0,1]);assert hetero['gains']['PRIVATE']>0 and hetero['gains']['PRIVATE']>hetero['gains']['SHARED'] and hetero['gains']['PRIVATE']>hetero['gains']['ROTATE'];assert max(abs(v) for v in null['gains'].values())<1e-9;return dict(HETEROGENEOUS=hetero,NULL=null)

def dense(p,codec,program,frames,values,phi):
    first,second=codec.pairs(program);k=program['field'];name,lo,hi,size,stride=prev.c.old.FIELDS[k];mask=np.uint64(((1<<(hi-lo))-1)<<lo);group=codec.book[first]&~mask;lookup=dict(zip(map(int,frames),map(float,values)));v=np.asarray([lookup.get(int(g),0.) for g in group]);return prev.c.old.read(p,first,second,v*phi)
