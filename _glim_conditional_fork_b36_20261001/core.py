"""Legal-Fork masked residual credit on an unchanged original RECENT parent."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
bridge=module('b35_parent',ROOT/'_glim_parent_prefix_b35_20261001/core.py')
program=module('b29_inputs',ROOT/'_glim_ordered_endpoints_b29_20261001/core.py'); old=program.old
def codec_load():
    a=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); c=bridge.fork.Codec.__new__(bridge.fork.Codec)
    for n in ('nodes','book','order','rank'): setattr(c,n,a[n])
    c.reps=a['reps'].tolist(); return c
def target_rank(y,codec):
    r=np.full(len(y),-1,dtype=np.int64); han=(y>=0xac00)&(y<=0xd7a3); r[han]=codec.rank[(y[han]-0xac00).astype(np.int64)]; return r
def pool_for(data,rows,codec):
    rank=target_rank(data['y'][rows],codec); hist=np.bincount(rank[rank>=0],minlength=11172); pref=np.append(0,np.cumsum(hist,dtype=np.int64)); support=[]
    for ni,node in enumerate(codec.nodes):
        lo,hi,mid=map(int,node[:3])
        if mid<0: continue
        left=int(pref[mid]-pref[lo]); right=int(pref[hi]-pref[mid]); support.append(dict(node=ni,left=left,right=right,total=left+right))
    eligible=[s for s in support if s['total']>=2048 and min(s['left'],s['right'])>=512]
    eligible.sort(key=lambda s:(-min(s['left'],s['right']),-s['total'],s['node']))
    return [s['node'] for s in eligible[:16]],dict(all_support=support,eligible=eligible,pool_limit=16)
class PrefixParent:
    def __init__(self,tables,codec):
        self.tables,self.codec=tables,codec
        self.index={n:bridge.fork.SparseRangeIndex(tables[n].key,tables[n].count,codec) for n in bridge.NAMES}
    def mass(self,data,rows,ids):
        nodes=self.codec.nodes[ids]; lo,hi=nodes[:,0],nodes[:,1]
        out=np.tile((hi-lo)*old.UNIFORM,(len(rows),1))
        for n,alpha in zip(bridge.NAMES,bridge.ALPHA):
            t=self.tables[n]; a=np.zeros(len(rows),dtype=np.uint64) if n=='U' else old.addresses(data,n)[rows]
            ix=np.searchsorted(t.address,a); safe=np.minimum(ix,len(t.address)-1); valid=(ix<len(t.address))&(t.address[safe]==a)
            counts=self.index[n].query(safe[:,None],lo[None,:],hi[None,:])*valid[:,None]; total=t.total[safe]*valid
            active=data['q'][rows]>=0 if n in ('u','RECENT') else np.ones(len(rows),dtype=bool)
            out[active]=(counts[active]+alpha*out[active])/(total[active,None]+alpha)
        return out
def relations(data,rows,parent,pool):
    rank=target_rank(data['y'][rows],parent.codec); info=[]
    for ni in pool:
        node=parent.codec.nodes[ni]; lo,hi,mid=map(int,node[:3]); r=np.flatnonzero((rank>=lo)&(rank<hi))
        mass=parent.mass(data,rows[r],[int(node[3]),int(node[4])]); b=mass[:,1]/mass.sum(axis=1); t=(rank[r]>=mid).astype(float)
        assert np.all((b>0)&(b<1)); info.append(dict(rows=r,b=b,t=t,residual=t-b,variance=b*(1-b)))
    return dict(n=len(rows),info=info)
def encoded(X,fs):
    out=np.zeros(len(X),dtype=np.uint8)
    for i,f in enumerate(fs): out|=X[:,f]<<i
    return out
def moments(R,code):
    N=np.zeros((4,len(R['info'])),dtype=np.int64); G=np.zeros_like(N,dtype=float); H=G.copy()
    for j,s in enumerate(R['info']):
        c=code[s['rows']]; N[:,j]=np.bincount(c,minlength=4); G[:,j]=np.bincount(c,weights=s['residual'],minlength=4); H[:,j]=np.bincount(c,weights=s['variance'],minlength=4)
    return N,G,H
def learned(G,H): return np.clip(G/(H+1),-1.,1.)
def gains(coef,info): return (coef*info['t']-np.log1p(info['b']*np.expm1(coef)))/math.log(2)
def charge(children,M,N,Q):
    Q=max(6,Q); return max((children-1)*math.log2(M*Q)+children*math.log2(3)+math.log2(N)+1,(children-1)*math.log2(M*Q)+children*.5*math.log2(N)+1)
def root_choice(R,V):
    _,G,H=moments(R,np.zeros(R['n'],dtype=np.uint8)); theta=learned(G,H)[0]
    val=np.asarray([gains(theta[j],v).sum() for j,v in enumerate(V['info'])]); Q=max(6,len(theta)); cost=max(math.log2(Q)+math.log2(3)+math.log2(R['n'])+1,math.log2(Q)+.5*math.log2(R['n'])+1)
    j=int(np.argmax(val)); take=val[j]>cost
    return dict(query=j if take else None,theta_inner=float(theta[j]) if take else 0.,select_gain_bits=float(val[j]) if take else 0.,penalty_bits=cost,all_theta_inner=theta.tolist(),all_select_gain_bits=val.tolist())
def select(X,V,candidates,R,RV,root):
    ranks=[]; proposals=[]; Q=len(R['info'])
    for ci,fs in enumerate(candidates):
        N,G,H=moments(R,encoded(X,fs)); coef=learned(G,H); r=[None]*Q
        for j in range(Q):
            present=np.flatnonzero(N[:,j])
            if len(present)<2 or N[present,j].min()<512: continue
            cost=charge(len(present),len(candidates),len(X),Q); value=float((G[:,j]*coef[:,j]-.5*(H[:,j]+1)*coef[:,j]**2).sum()/math.log(2)-cost)
            r[j]=value; proposals.append((value,ci,j,coef[:,j].copy(),present.tolist(),cost))
        ranks.append(r)
    proposals.sort(key=lambda p:(-p[0],p[1],p[2])); short=proposals[:24]; entries=[]; best=None; score=0.
    for rank,ci,j,theta,present,cost in sorted(short,key=lambda p:(p[1],p[2])):
        group=encoded(V,candidates[ci])[RV['info'][j]['rows']]; val=float(gains(theta[group],RV['info'][j]).sum()); current=val-root['select_gain_bits']-cost
        entry=dict(candidate_index=ci,query=j,rank_bits=rank,theta_inner=theta.tolist(),present=present,penalty_bits=cost,select_gain_bits=val,score_bits=current); entries.append(entry)
        if current>score+1e-9: score=current; best=dict(entry,features=list(candidates[ci]))
    return best,dict(candidate_count=len(candidates),eligible_pairs=len(proposals),all_ranks=ranks,shortlist=entries,shortlist_limit=24)
def refit(model,X,R,root):
    j=root['query'] if model is None else model['query']
    if j is None: return dict(features=None,query=None,theta=[0.]*4)
    group=np.zeros(R['n'],dtype=np.uint8) if model is None else encoded(X,model['features']); N,G,H=moments(R,group); theta=learned(G,H)[:,j]
    if model is None: return dict(features=None,query=j,theta=[float(theta[0])]*4)
    return dict(model,theta=theta.tolist(),moment_N=N[:,j].tolist(),moment_G=G[:,j].tolist(),moment_H=H[:,j].tolist())
def log_ratio(model,X,R):
    out=np.zeros(R['n']); j=model['query']
    if j is None: return out
    s=R['info'][j]; group=np.zeros(len(s['rows']),dtype=np.uint8) if model['features'] is None else encoded(X,model['features'])[s['rows']]; theta=np.asarray(model['theta'])[group]
    out[s['rows']]=theta*s['t']-np.log1p(s['b']*np.expm1(theta)); return out
