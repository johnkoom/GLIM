import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math,importlib.util
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_joint_binding_b79_20261004'
spec=importlib.util.spec_from_file_location('b79_frozen_core',OLD/'core.py');legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def save(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def expert_matrix(M,p,L):
    top=L.max(axis=1);T=np.exp(L-top[:,None]);root=(p*T).sum(axis=1);b=p[:,0]*T[:,0];mass=p[:,1:].sum(axis=1)
    F=np.column_stack([root,np.where(M,(b[:,None]+mass[:,None]*T[:,1:])[:,None,:],root[:,None,None]).reshape(len(M),-1)])
    assert np.all(F>0);return F/root[:,None]
def reduce_columns(F,prior,warm):
    mapping={};inverse=[];first=[]
    for k in range(F.shape[1]):
        key=F[:,k].tobytes()
        if key not in mapping:mapping[key]=len(first);first.append(k)
        inverse.append(mapping[key])
    inv=np.array(inverse,dtype=np.int32);a=np.bincount(inv,weights=prior);x=np.bincount(inv,weights=warm)
    return F[:,first],a,x,inv
def direct(F,a,x):
    total=F@x;g=F.T@(1/total)+a/x;obj=float(np.log(total).sum()+np.dot(a,np.log(x)));gap=float(g.max()-np.dot(x,g))
    return obj,g,gap
def direction(F,a,x):
    U=F/(F@x)[:,None];dinv=x*x/a;W=U*np.sqrt(dinv)[None,:];S=np.eye(len(U))+W@W.T
    def inverse(v):return dinv*v-dinv*(U.T@np.linalg.solve(S,U@(dinv*v)))
    v=inverse(np.ones(len(x)))
    for refinement in range(2):
        residual=np.ones(len(x))-(U.T@(U@v)+v/dinv)
        if np.max(np.abs(residual))<=1e-7:break
        v+=inverse(residual)
    residual=float(np.max(np.abs(U.T@(U@v)+v/dinv-1)))
    assert residual<=1e-7 and v.sum()>0
    d=x-v/v.sum();assert abs(d.sum())<=1e-10
    return d,residual
def fit(F,prior,warm,callback,available=100):
    reduced,a,x,inv=reduce_columns(F,prior,warm);initial=direct(reduced,a,x)[0];updates=0
    for iteration in range(min(100,available)+1):
        obj,g,gap=direct(reduced,a,x)
        callback(dict(iteration=iteration,objective=obj,gap_nats=gap,groups=len(x),update=False))
        if gap<=.01:break
        if updates>=min(100,available):break
        d,residual=direction(reduced,a,x);slope=float(g@d);assert slope>0
        negative=d<0;alpha=min(1.,.99*float(np.min(-x[negative]/d[negative]))) if np.any(negative) else 1.
        accepted=False
        for backtrack in range(40):
            trial=x+alpha*d
            if np.all(trial>0):
                trial/=trial.sum();new=direct(reduced,a,trial)[0]
                if new>=obj+1e-4*alpha*slope:accepted=True;break
            alpha*=.5
        assert accepted,'TRAIN line search failed'
        callback(dict(iteration=iteration,update=True,alpha=alpha,Hsolve_residual=residual,direction_sum=float(d.sum()),slope=slope,objective_after=new))
        x=trial;updates+=1
    pi=x[inv]*prior/a[inv];fullobj,fullg,fullgap=direct(F,prior,pi)
    assert np.all(pi>0) and abs(pi.sum()-1)<1e-12
    return pi,inv,dict(certified=fullgap<=.01,gap_nats=fullgap,groups=len(x),experts=len(pi),updates=updates,full_positive_objective=fullobj,group_objective_improvement=obj-initial)
