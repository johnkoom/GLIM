import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import sys,json,hashlib,math,importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
H=Path(__file__).resolve().parent;R=H.parent;B85=R/'_glim_conditional_templates_b85_20261004'
spec=importlib.util.spec_from_file_location('b85_frozen_basis',B85/'core.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for e in read(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']

def action_weights(theta,groups,prior):
    full=np.c_[np.zeros(len(theta)),theta]
    logits=np.log(prior)+full[groups]
    return np.exp(logits-logsumexp(logits,axis=1)[:,None])

def objective(flat,groups,prior,ca,G,ridge=4):
    D=prior.shape[1];theta=flat.reshape(G,D-1);w=action_weights(theta,groups,prior)
    ll=ca['lp0']+np.log(w[:,0]);known=ca['cat']>0;at=np.flatnonzero(known)
    ll[known]=np.logaddexp(ll[known],ca['lb'][known]+np.log(w[at,ca['cat'][known]]))
    resp=np.zeros_like(w);resp[:,0]=np.exp(ca['lp0']+np.log(w[:,0])-ll)
    resp[at,ca['cat'][known]]=1-resp[at,0]
    grad=np.zeros((G,D));np.add.at(grad,groups,w-resp)
    value=-float(ll.sum())+.5*ridge*float((theta*theta).sum())
    return value,(grad[:,1:]+ridge*theta).ravel()

def fit(groups,prior,ca,G,ridge=4):
    start=np.zeros(G*(prior.shape[1]-1))
    result=minimize(objective,start,args=(groups,prior,ca,G,ridge),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=200,maxfun=10000,maxls=30,ftol=1e-12,gtol=1e-6))
    value,grad=objective(result.x,groups,prior,ca,G,ridge)
    gap=float(np.max(np.abs(grad)));assert gap<=.001, f'local stationarity not met: {gap}'
    return result.x.reshape(G,prior.shape[1]-1),dict(iterations=int(result.nit),calls=int(result.nfev),
        objective=value,max_abs_gradient=gap,local_stationarity_only=True,optimizer_success=bool(result.success),message=str(result.message))

def sources(model,rows):
    b,a=old.indices(rows,model['source'],model['context']);valid=(b>=0)&(a>=0)
    bx,_=old.indices(rows,model['source_exact_words'],model['context_exact_words'])
    pri=np.tile(np.asarray(model['global_weights']),(len(rows),1));good=bx>=0
    pri[good]=np.asarray(model['models']['SOURCE_EXACT'])[bx[good]]
    return b,a,valid,pri

ARMS=('JOINT','GLOBAL_RETILT','SOURCE_CLASS','CONTEXT_CLASS','SHUFFLED_CONTEXT','NONE_MASS')
def groups(model,b,a,valid,shuffled):
    z=np.asarray(model['z'])[b[valid]];c=np.asarray(model['c'])[a[valid]]
    return dict(JOINT=z*4+c,GLOBAL_RETILT=np.zeros(int(valid.sum()),int),SOURCE_CLASS=z,
                CONTEXT_CLASS=c,SHUFFLED_CONTEXT=z*4+np.asarray(shuffled)[a[valid]],NONE_MASS=z*4+c)
COUNTS=dict(JOINT=16,GLOBAL_RETILT=1,SOURCE_CLASS=4,CONTEXT_CLASS=4,SHUFFLED_CONTEXT=16,NONE_MASS=16)

def fit_mass(g,prior,ca,G):
    # One shared word-vs-NONE log odds per group, same actual mixture objective.
    D=prior.shape[1]
    def fun(t):
        value,grad=objective(np.repeat(t,D-1),g,prior,ca,G,0)
        return value+2*float((t*t).sum()),grad.reshape(G,D-1).sum(axis=1)+4*t
    res=minimize(fun,np.zeros(G),jac=True,method='L-BFGS-B',options=dict(maxiter=200,maxfun=10000,maxls=30,ftol=1e-12,gtol=1e-6))
    val,grad=fun(res.x);err=float(np.max(np.abs(grad)));write('NONE_MASS_FIT_ATTEMPT.json',dict(parameters=res.x.tolist(),objective=float(val),max_abs_gradient=err,iterations=int(res.nit),calls=int(res.nfev),optimizer_success=bool(res.success),message=str(res.message)));assert err<=.001
    return np.tile(res.x[:,None],(1,D-1)),dict(iterations=int(res.nit),calls=int(res.nfev),objective=val,max_abs_gradient=err,local_stationarity_only=True,optimizer_success=bool(res.success),message=str(res.message))

def logs(theta,g,prior,ca):
    w=action_weights(np.asarray(theta),g,prior)
    lp=ca['lp0']+np.log(w[:,0]);known=ca['cat']>0;at=np.flatnonzero(known)
    lp[known]=np.logaddexp(lp[known],ca['lb'][known]+np.log(w[at,ca['cat'][known]]))
    return lp

def predict(model,new,rows):
    ca=old.cache(rows,model['base'],model['vocab']);b,a,valid,pri=sources(model,rows)
    baseline=logs(np.zeros((1,pri.shape[1]-1)),np.zeros(len(rows),int),pri,ca)
    out={'REF_SOURCE_EXACT':baseline};gs=groups(model,b,a,valid,new['shuffled_context'])
    for arm in ARMS:
        lp=baseline.copy();lp[valid]=logs(new['theta'][arm],gs[arm],pri[valid],old.subset(ca,valid));out[arm]=lp
    assert all(np.all(np.isfinite(x)) and np.max(x)<=1e-12 for x in out.values())
    return out,valid

