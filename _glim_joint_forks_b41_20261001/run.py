"""Provided canonical source condition with a joint legal-Fork rule."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import importlib.util,json,math,hashlib,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
s=importlib.util.spec_from_file_location('b36_unchanged',ROOT/'_glim_conditional_fork_b36_20261001/core.py'); prior=importlib.util.module_from_spec(s); s.loader.exec_module(prior)
M,N,Q=1190,20000,6
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def charge(k):
    if not k: return 0.
    subset=1+math.log2(Q) if k==1 else 1+math.log2(Q-1)+math.log2(math.comb(Q,k))
    C=2*k; parameter=max(C*math.log2(3)+math.log2(N),C*.5*math.log2(N))
    return math.log2(M)+subset+parameter+1

def counts(codec,pool,per_source,signal=True):
    out=[{},{}]
    for z in (0,1):
        for ni in pool:
            lo,hi,mid=map(int,codec.nodes[ni,:3]); total=per_source//2; nr=total*(55 if z==0 else 45)//100 if signal else total//2
            out[z][int(codec.order[lo])]=total-nr; out[z][int(codec.order[mid])]=nr
    return out

def moments(codec,pool,parents,events,flags):
    NN=np.zeros((2,2),dtype=np.int64); G=np.zeros((2,2)); H=G.copy(); b=np.zeros((2,2))
    for z in (0,1):
        group=flags[z]
        for j,ni in enumerate(pool):
            lo,hi,mid=map(int,codec.nodes[ni,:3]); mass=sum(parents[z][codec.order[lo:hi]]); b[group,j]=sum(parents[z][codec.order[mid:hi]])/mass
            n=sum(c for glyph,c in events[z].items() if lo<=int(codec.rank[glyph])<hi); t=sum(c for glyph,c in events[z].items() if mid<=int(codec.rank[glyph])<hi)
            NN[group,j]=n; G[group,j]=t-n*b[group,j]; H[group,j]=n*b[group,j]*(1-b[group,j])
    return NN,G,H,b

def path_logratio(codec,parent,theta):
    out=np.zeros(11172)
    for ni,value in theta.items():
        lo,hi,mid=map(int,codec.nodes[ni,:3]); mass0=parent[codec.order[lo:mid]].sum(); mass1=parent[codec.order[mid:hi]].sum(); b=mass1/(mass0+mass1); norm=math.log1p(b*math.expm1(value))
        out[codec.order[lo:mid]]-=norm; out[codec.order[mid:hi]]+=value-norm
    return out

def inspect_case(codec,pool,parents,fit,select,flags):
    nn,g,h,b=moments(codec,pool,parents,fit,flags); coef=np.clip(g/(h+1),-1.,1.); scores=[]; probabilities={}; error=0.
    for k in (0,1,2):
        for subset in itertools.combinations(range(2),k):
            gain=0.; qs=[]
            for z in (0,1):
                theta={pool[j]:float(coef[flags[z],j]) for j in subset}; q,_,mass=codec.read(parents[z],theta)
                assert np.all(q>0) and abs(q.sum()+.02-1)<1e-12
                factor=path_logratio(codec,parents[z],theta); error=max(error,float(np.max(np.abs(np.log(q/parents[z])-factor))))
                for glyph,c in select[z].items(): gain+=c*math.log2(q[glyph]/parents[z][glyph])
                for glyph in select[z]: assert abs(math.log(codec.point(glyph,mass,theta)/q[glyph]))<1e-12
                qs.append(q)
            cost=charge(k); scores.append(dict(subset=list(subset),gain_bits=gain,cost_bits=cost,score_bits=gain-cost)); probabilities[tuple(subset)]=qs
    best=max(scores,key=lambda v:v['score_bits']); assert error<1e-12
    return dict(N=nn.tolist(),G=g.tolist(),H=h.tolist(),b=b.tolist(),theta=coef.tolist(),scores=scores,selected=best['subset'],joint_path_max_error=error),probabilities

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    codec=prior.codec_load(); pool=list(map(int,codec.nodes[0,[3,4]])); assert all(codec.nodes[ni,2]>=0 for ni in pool)
    parent=np.empty(11172)
    for ni in pool:
        lo,hi,mid=map(int,codec.nodes[ni,:3])
        parent[codec.order[lo:mid]]=.245/(mid-lo); parent[codec.order[mid:hi]]=.245/(hi-mid)
    assert np.all(parent>0) and abs(parent.sum()-.98)<1e-12
    words=['가나다','가라다']; states=[]; flags=[]
    for w in words:
        packed=0
        for ch in w: packed=(packed<<58)|int(codec.book[ord(ch)-0xac00])
        states.append([len(w),str(packed)]); flags.append((packed>>(58+44))&1)
    assert set(flags)=={0,1}; fit=counts(codec,pool,10000); select=counts(codec,pool,4000); parents=[parent,parent]
    valid,prob=inspect_case(codec,pool,parents,fit,select,flags); oldcost=prior.charge(2,M,N,Q)
    assert abs(charge(1)-oldcost-1)<1e-12
    singles=[v for v in valid['scores'] if len(v['subset'])==1]; joint=next(v for v in valid['scores'] if len(v['subset'])==2)
    assert all(v['gain_bits']<oldcost and v['gain_bits']<v['cost_bits'] for v in singles) and joint['score_bits']>0 and valid['selected']==[0,1]
    null,_=inspect_case(codec,pool,parents,counts(codec,pool,10000,False),counts(codec,pool,4000,False),flags); assert null['selected']==[]
    known=[]
    for z in (0,1):
        theta=math.log(.55/.45)*(1 if z==0 else -1); known.append(codec.read(parent,{ni:theta for ni in pool})[0])
    duplicate,_=inspect_case(codec,pool,known,fit,select,flags); assert duplicate['selected']==[] and np.max(np.abs(duplicate['theta']))<1e-10
    nn,g,h,b=moments(codec,pool,parents,fit,flags); half=[{glyph:c//2 for glyph,c in row.items()} for row in fit]; hn,hg,hh,_=moments(codec,pool,parents,half,flags); assert np.array_equal(nn,2*hn) and np.allclose(g,2*hg,atol=1e-12,rtol=0) and np.allclose(h,2*hh,atol=1e-12,rtol=0)
    nested={0:.1,pool[0]:.2,pool[1]:-.3}; nq,_,_=codec.read(parent,nested); nested_error=float(np.max(np.abs(np.log(nq/parent)-path_logratio(codec,parent,nested)))); assert nested_error<1e-12
    zero=codec.read(parent,{ni:0. for ni in pool})[0]; zero_error=float(np.max(np.abs(zero/parent-1))); assert zero_error<1e-12
    swapgain=sum(c*math.log2(prob[(0,1)][1-z][glyph]/parent[glyph]) for z in (0,1) for glyph,c in select[z].items()); assert swapgain<0
    np.savez(HERE/'PROBABILITIES.npz',parent=parent,nested=nq,joint0=prob[(0,1)][0],joint1=prob[(0,1)][1],known0=known[0],known1=known[1])
    out=dict(status='PASS_COMPONENT',source_words=words,source_flags=flags,source_states=states,pool=pool,M=M,Nfit=N,Qcharge=Q,valid=valid,NULL=null,already_known=duplicate,old_single_cost_bits=oldcost,nested_theta={str(k):v for k,v in nested.items()},nested_path_max_error=nested_error,NULL_parent_recovery_error=zero_error,fixed_parent_moments_compose=True,swap_gain_bits=swapgain,Han_mass=.98,outside_mass=.02,probability_archive_sha256=sha(HERE/'PROBABILITIES.npz'),claim='Provided source/queries; synthetic distributed relation, not natural LM gain or GLIM uniqueness')
    (HERE/'RESULT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps({k:out[k] for k in ('status','source_flags','pool','old_single_cost_bits','valid','nested_path_max_error','swap_gain_bits')}))
if __name__=='__main__': main()
