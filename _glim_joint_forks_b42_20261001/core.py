"""One source predicate, up to two legal Forks; B38 inputs and parents unchanged."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,math,itertools,heapq
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b38_fixed_inputs',ROOT/'_glim_internal_read_b38_20261001/core.py'); previous=importlib.util.module_from_spec(s); s.loader.exec_module(previous)
def __getattr__(name): return getattr(previous,name)
def subsets(Q): return np.asarray([(j,-1) for j in range(Q)]+list(itertools.combinations(range(Q),2)),dtype=np.int16)
def queries(pair): return [int(j) for j in pair if j>=0]
def charge(C,k,M,N,Q,root=False):
    Q=max(6,Q); factor=1 if root else C-1; source=0 if root else factor*math.log2(M)
    output=1+factor*math.log2(Q) if k==1 else 1+math.log2(Q-1)+factor*math.log2(math.comb(Q,k))
    D=C*k; parameter=max(D*math.log2(3)+math.log2(N),D*.5*math.log2(N))
    return source+output+parameter+1
def root_choice(R,V):
    _,G,H=previous.moments(R,np.zeros(R['n'],dtype=np.uint8)); coef=previous.learned(G,H)[0]; gain=np.asarray([previous.gains(coef[j],s).sum() for j,s in enumerate(V['info'])]); table=subsets(len(coef)); entries=[]; best=None; value=0.
    for si,pair in enumerate(table):
        js=queries(pair); cost=charge(1,len(js),1,R['n'],len(coef),True); g=float(gain[js].sum()); score=g-cost; entries.append(dict(subset_index=si,queries=js,select_gain_bits=g,penalty_bits=cost,score_bits=score))
        if score>value+1e-9: best=si; value=score
    js=[] if best is None else queries(table[best]); return dict(queries=js,subset_index=best,theta_inner=coef[js].tolist(),select_gain_bits=0. if best is None else entries[best]['select_gain_bits'],all_theta_inner=coef.tolist(),all_select_gain_bits=gain.tolist(),entries=entries)
def rank_values(N,G,H,M,allN,table):
    coef=previous.learned(G,H); fit=np.sum(G*coef-.5*(H+1)*coef**2,axis=0)/math.log(2); Q=N.shape[1]; present=N>0; count=present.sum(axis=0); valid=(count>=2)&(np.where(present,N,np.iinfo(np.int64).max).min(axis=0)>=512)
    row=np.full(len(table),np.nan)
    for C in (2,3,4):
        ix=np.flatnonzero(valid&(count==C)); row[ix]=fit[ix]-charge(C,1,M,allN,Q)
    if len(table)>Q:
        aa,bb=table[Q:,0],table[Q:,1]; union=(present[:,aa]|present[:,bb]).sum(axis=0); ok=valid[aa]&valid[bb]
        for C in (2,3,4):
            ix=np.flatnonzero(ok&(union==C)); row[Q+ix]=fit[aa[ix]]+fit[bb[ix]]-charge(C,2,M,allN,Q)
    return row,coef
def select(X,V,candidates,R,RV,root):
    Q=len(R['info']); table=subsets(Q); ranks=np.empty((len(candidates),len(table))); heap=[]
    for ci,fs in enumerate(candidates):
        N,G,H=previous.moments(R,previous.encoded(X,fs)); row,_=rank_values(N,G,H,len(candidates),len(X),table); ranks[ci]=row
        for si in np.flatnonzero(np.isfinite(row)):
            item=(float(row[si]),-ci,-int(si))
            if len(heap)<24: heapq.heappush(heap,item)
            elif item>heap[0]: heapq.heapreplace(heap,item)
    short=sorted(((-ci,-si,v) for v,ci,si in heap),key=lambda t:(t[0],t[1])); entries=[]; best=None; score=0.; cache={}
    for ci,si,rank in short:
        if ci not in cache: cache[ci]=previous.moments(R,previous.encoded(X,candidates[ci]))
        N,G,H=cache[ci]; coef=previous.learned(G,H); js=queries(table[si]); group=previous.encoded(V,candidates[ci]); gain=float(sum(previous.gains(coef[group[s['rows']],j],s).sum() for j in js for s in (RV['info'][j],))); union=np.flatnonzero(np.any(N[:,js]>0,axis=1)); cost=charge(len(union),len(js),len(candidates),len(X),Q); current=gain-root['select_gain_bits']-cost
        entry=dict(candidate_index=ci,subset_index=si,queries=js,rank_bits=rank,theta_inner=coef[:,js].tolist(),present=union.tolist(),penalty_bits=cost,select_gain_bits=gain,score_bits=current); entries.append(entry)
        if current>score+1e-9: score=current; best=dict(entry,features=list(candidates[ci]))
    counts=np.isfinite(ranks); scan=dict(candidate_count=len(candidates),registered_subset_count=len(table),eligible_single_pairs=int(counts[:,:Q].sum()),eligible_joint_pairs=int(counts[:,Q:].sum()),eligible_rules=int(counts.sum()),shortlist=entries,shortlist_limit=24)
    return best,scan,ranks
def refit(model,X,R,root):
    js=root['queries'] if model is None else model['queries']
    if not js: return dict(features=None,queries=[],theta=[[],[],[],[]])
    group=np.zeros(R['n'],dtype=np.uint8) if model is None else previous.encoded(X,model['features']); N,G,H=previous.moments(R,group); coef=previous.learned(G,H)[:,js]
    if model is None: return dict(features=None,queries=js,theta=np.tile(coef[0],(4,1)).tolist())
    return dict(model,theta=coef.tolist(),moment_N=N[:,js].tolist(),moment_G=G[:,js].tolist(),moment_H=H[:,js].tolist())
def log_ratio(model,X,R):
    out=np.zeros(R['n']); js=model['queries']
    if not js: return out
    group=np.zeros(R['n'],dtype=np.uint8) if model['features'] is None else previous.encoded(X,model['features']); coef=np.asarray(model['theta'])
    for k,j in enumerate(js):
        info=R['info'][j]; value=coef[group[info['rows']],k]; out[info['rows']]+=value*info['t']-np.log1p(info['b']*np.expm1(value))
    return out
