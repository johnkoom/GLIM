"""One-step offset Newton credit, additive moments, normalized relation reads."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('b31_distribution',ROOT/'_glim_normalized_residual_b31_20261001/core.py')
base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
program=base.program; old=base.old
output_queries=base.output_queries; group_flags=base.group_flags; parent_masses=base.parent_masses
relation_arrays=base.relation_arrays; encoded=base.encoded


def moments(b,t,code):
    N=np.bincount(code,minlength=4)
    G=np.column_stack([np.bincount(code,weights=t[:,j]-b[:,j],minlength=4) for j in range(6)])
    H=np.column_stack([np.bincount(code,weights=b[:,j]*(1-b[:,j]),minlength=4) for j in range(6)])
    return N,G,H


def learned(G,H): return np.clip(G/(H+1),-1.,1.)


def penalty(children,M,N):
    original=(children-1)*math.log2(M*6)+children*math.log2(3)+math.log2(N)+1
    continuous=(children-1)*math.log2(M*6)+children*.5*math.log2(N)+1
    return max(original,continuous)


def gains(theta,b,t):
    return (t*theta-np.log1p(b*np.expm1(theta)))/math.log(2)


def root_choice(b,t,bv,tv):
    N,G,H=moments(b,t,np.zeros(len(b),dtype=np.uint8)); theta=learned(G,H)[0]
    val=gains(theta,bv,tv).sum(axis=0)
    cost=max(math.log2(6)+math.log2(3)+math.log2(len(b))+1,math.log2(6)+.5*math.log2(len(b))+1)
    j=int(np.argmax(val)); positive=val[j]>cost
    return dict(query=j if positive else None,theta_inner=float(theta[j]) if positive else 0.,select_gain_bits=float(val[j]) if positive else 0.,penalty_bits=cost,all_theta_inner=theta.tolist(),all_select_gain_bits=val.tolist())


def select(Xfit,Xval,candidates,b,t,bv,tv,root):
    ranks=[]; proposals=[]
    for ci,fs in enumerate(candidates):
        N,G,H=moments(b,t,encoded(Xfit,fs)); present=np.flatnonzero(N)
        if len(present)<2 or N[present].min()<512:
            ranks.append(None); continue
        theta=learned(G,H); cost=penalty(len(present),len(candidates),len(Xfit))
        value=((G*theta-.5*(H+1)*theta**2).sum(axis=0)/math.log(2)-cost)
        ranks.append(value.tolist())
        for j in range(6): proposals.append((float(value[j]),ci,j,theta[:,j].copy(),present.tolist(),cost))
    proposals.sort(key=lambda p:(-p[0],p[1],p[2])); short=proposals[:24]
    evaluated=[]; best=None; bestscore=0.
    for rank,ci,j,theta,present,cost in sorted(short,key=lambda p:(p[1],p[2])):
        code=encoded(Xval,candidates[ci]); val=float(gains(theta[code],bv[:,j],tv[:,j]).sum())
        score=val-root['select_gain_bits']-cost
        entry=dict(candidate_index=ci,query=j,rank_bits=rank,theta_inner=theta.tolist(),present=present,penalty_bits=cost,select_gain_bits=val,score_bits=score)
        evaluated.append(entry)
        if score>bestscore+1e-9:
            bestscore=score; best=dict(entry,features=list(candidates[ci]))
    return best,dict(candidate_count=len(candidates),eligible_candidates=sum(r is not None for r in ranks),all_ranks=ranks,shortlist=evaluated,shortlist_limit=24)


def refit(model,X,b,t,root):
    if model is None:
        j=root['query']
        theta=float(learned(*moments(b,t,np.zeros(len(b),dtype=np.uint8))[1:])[0,j]) if j is not None else 0.
        return dict(features=None,query=j,theta=[theta]*4)
    N,G,H=moments(b,t,encoded(X,model['features'])); j=model['query']; theta=learned(G,H)[:,j]
    return dict(model,theta=theta.tolist(),moment_N=N.tolist(),moment_G=G[:,j].tolist(),moment_H=H[:,j].tolist())


def log_ratio(model,X,b,t):
    if model['query'] is None: return np.zeros(len(b))
    code=np.zeros(len(b),dtype=np.uint8) if model['features'] is None else encoded(X,model['features'])
    theta=np.asarray(model['theta'])[code]; j=model['query']
    return theta*t[:,j]-np.log1p(b[:,j]*np.expm1(theta))
