"""Normalized scalar relation corrections over a frozen full-output parent."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util, math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('b29_program',ROOT/'_glim_ordered_endpoints_b29_20261001/core.py')
program=importlib.util.module_from_spec(spec); spec.loader.exec_module(program)
old=program.old
GRID=np.asarray([0.,-1.,1.])
FIELDS=((0,18),(18,23),(23,33),(33,37),(37,53),(53,58))


def output_queries(book):
    return [next(i for i in range(lo,hi) if len({(v>>i)&1 for v in book})==2)
            for lo,hi in FIELDS]


def group_flags(target,book,bits):
    han=(target>=0xac00)&(target<=0xd7a3)
    idx=np.clip(target.astype(np.int64)-0xac00,0,11171)
    return np.column_stack([han]+[han*np.asarray([(v>>i)&1 for v in book],dtype=np.uint8)[idx] for i in bits]).astype(float)


def projected_table(table,book,bits):
    flags=group_flags(table.key%old.RADIX,book,bits)
    ai=(table.key//old.RADIX).astype(np.int64)
    return np.column_stack([np.bincount(ai,weights=table.count*flags[:,j],minlength=len(table.address)) for j in range(7)])


def parent_masses(data,rows,tables,book,bits):
    uniform=np.asarray([11172]+[sum((v>>i)&1 for v in book) for i in bits])*old.UNIFORM
    out=np.tile(uniform,(len(rows),1))
    for name,alpha in (('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)):
        t=tables[name]; address=(np.zeros(len(rows),dtype=np.uint64) if name=='U' else old.addresses(data,name)[rows])
        projection=projected_table(t,book,bits)
        ix=np.searchsorted(t.address,address); safe=np.minimum(ix,len(t.address)-1)
        valid=(ix<len(t.address))&(t.address[safe]==address)
        counts=projection[safe]*valid[:,None]; total=t.total[safe]*valid
        if name in ('u','RECENT'):
            active=data['q'][rows]>=0
            out[active]=(counts[active]+alpha*out[active])/(total[active,None]+alpha)
        else: out=(counts+alpha*out)/(total[:,None]+alpha)
    return out


def relation_arrays(data,rows,words,book,bits,tables):
    masses=parent_masses(data,rows,tables,book,bits)
    last=np.asarray([[((book[ord(w[-1])-0xac00]>>i)&1) if w else 0 for i in bits] for w in words],dtype=np.uint8)
    ref=last[data['b'][rows]]
    b=np.where(ref,masses[:,0,None]-masses[:,1:],masses[:,1:])
    targets=group_flags(data['y'][rows],book,bits)
    t=targets[:,0,None]*(targets[:,1:]!=ref)
    assert np.all((b>0)&(b<1))
    return b,t.astype(float)


def likelihood_grid(b,t):
    return np.stack([t*theta-np.log1p(b*np.expm1(theta)) for theta in GRID],axis=2)/math.log(2)


def encoded(X,fs):
    code=np.zeros(len(X),dtype=np.uint8)
    for k,f in enumerate(fs): code|=X[:,f]<<k
    return code


def totals(values,code):
    # groups x output query x theta; sufficient stats additive under fixed parent.
    out=np.zeros((4,6,3))
    for j in range(6):
        for k in (1,2): out[:,j,k]=np.bincount(code,weights=values[:,j,k],minlength=4)
    return out


def fitted(groups): return np.argmax(groups,axis=2)


def candidate_gain(stats,theta,present):
    return np.asarray([sum(stats[g,j,theta[g,j]] for g in present) for j in range(6)])


def root_choice(train,select):
    a=train.sum(axis=0); b=select.sum(axis=0); theta=np.argmax(a,axis=1)
    gains=b[np.arange(6),theta]; penalty=math.log2(6)+math.log2(3)+math.log2(len(train))+1
    j=int(np.argmax(gains)); gain=float(gains[j])
    return {'query':j if gain>penalty else None,'theta_index':int(theta[j]) if gain>penalty else 0,
            'select_gain_bits':gain if gain>penalty else 0.,'penalty_bits':penalty}


def select(Xfit,Xval,candidates,fitll,valll,root):
    best=None; score=0.; all_scores=[]; N=len(Xfit); M=len(candidates)
    for ci,fs in enumerate(candidates):
        code=encoded(Xfit,fs); sizes=np.bincount(code,minlength=4); present=np.flatnonzero(sizes)
        if len(present)<2 or sizes[present].min()<512:
            all_scores.append(None); continue
        a=totals(fitll,code); theta=fitted(a)
        b=totals(valll,encoded(Xval,fs)); gains=candidate_gain(b,theta,present)
        penalty=(len(present)-1)*math.log2(M*6)+len(present)*math.log2(3)+math.log2(N)+1
        scores=gains-root['select_gain_bits']-penalty
        j=int(np.argmax(scores)); current=float(scores[j]); all_scores.append(current)
        if current>score+1e-9:
            score=current; best={'features':list(fs),'candidate_index':ci,'query':j,
                'theta_indices_inner':theta[:,j].tolist(),'present':present.tolist(),
                'score_bits':current,'select_gain_bits':float(gains[j]),'penalty_bits':penalty}
    return best,all_scores


def refit(model,X,ll,root):
    if model is None:
        j=root['query']; k=int(np.argmax(ll[:,j,:].sum(axis=0))) if j is not None else 0
        return {'features':None,'query':j,'theta_indices':[k]*4}
    code=encoded(X,model['features']); stats=totals(ll,code)
    k=fitted(stats)[:,model['query']]
    return dict(model,theta_indices=k.tolist())


def log_ratio(model,X,b,t):
    if model['query'] is None: return np.zeros(len(b))
    codes=np.zeros(len(b),dtype=np.uint8) if model['features'] is None else encoded(X,model['features'])
    theta=GRID[np.asarray(model['theta_indices'])[codes]]; j=model['query']
    return theta*t[:,j]-np.log1p(b[:,j]*np.expm1(theta))
