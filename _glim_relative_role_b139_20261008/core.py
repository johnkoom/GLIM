"""Finite relative-role likelihood; no truth roles or hidden outputs are inputs."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from itertools import product
import hashlib, json
import numpy as np
H = Path(__file__).resolve().parent
load = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
PARTS = [list((0,)+v) for v in product((0,1),repeat=3)]
def save(name,value):
    p=H/name
    assert not p.exists(),p
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for row in load(H/'LOCK.json')['files']:
        assert sha(row['path'])==row['sha256'],row['path']
def inputs(book,rows):
    source = {d['key']:i for i,d in enumerate(book['sources'])}
    context = {d['key']:i for i,d in enumerate(book['contexts'])}
    s=np.array([source[r['source']] for r in rows])
    c=np.array([context[r['context']] for r in rows])
    p=np.array([book['sources'][i]['parent'] for i in s])
    return s,c,np.log(p/(1-p))
def design(kind,s,c,z,u):
    zs=np.array(z)[s];uc=np.array(u)[c]
    if kind=='GLOBAL': return np.ones((len(s),1)),np.ones((1,1))
    if kind=='SOURCE': return np.eye(2)[zs],np.eye(2)
    if kind=='CONTEXT': return np.eye(2)[uc],np.eye(2)
    if kind=='ADDITIVE':
        return np.column_stack((np.ones(len(s)),zs,uc)),np.array([[1,0,0],[1,0,1],[1,1,0],[1,1,1]],float)
    assert kind=='JOINT'
    return np.eye(4)[2*zs+uc],np.eye(4)
def fit(rows,book,kind,z,u,absolute=False):
    s,c,parent=inputs(book,rows)
    n=np.array([r['n'] for r in rows],float)
    k=np.array([r['output0'] for r in rows],float)
    a=np.zeros_like(parent) if absolute else parent
    X,S=design(kind,s,c,z,u)
    P=S.T@S
    reference=float((k*parent-n*np.logaddexp(0,parent)).sum())
    def evaluate(v):
        t=a+X@v
        p=1/(1+np.exp(-t))
        ll=float((k*t-n*np.logaddexp(0,t)).sum())
        value=-(ll-reference)+.5*float(v@P@v)
        grad=X.T@(n*p-k)+P@v
        Hessian=X.T@((n*p*(1-p))[:,None]*X)+P
        return value,grad,Hessian,ll
    v=np.zeros(X.shape[1])
    iterations=0
    for iterations in range(40):
        val,grad,Hess,ll=evaluate(v)
        if float(np.max(np.abs(grad)))<1e-8:break
        delta=np.linalg.solve(Hess,grad)
        for halves in range(20):
            step=2.**(-halves)
            new=v-step*delta
            nv=evaluate(new)[0]
            if nv<=val-1e-4*step*float(grad@delta)+1e-12:
                v=new;break
        else: raise AssertionError('Line search exhausted')
    val,grad,Hess,ll=evaluate(v)
    gap=float(np.max(np.abs(grad)))
    assert gap<=1e-6,(kind,z,u,gap)
    return {'kind':kind,'z':list(z),'u':list(u),'absolute':absolute,
            'coefficients':v.tolist(),'theta':(S@v).tolist(),
            'penalized_loglik_nats':ll-.5*float(v@P@v),
            'training_loglik_nats':ll,'gradient_max':gap,'iterations':iterations,
            'stationarity_global_fixed_membership':True}
def best(records):
    return min(records,key=lambda r:(-round(r['penalized_loglik_nats'],10),r['z'],r['u']))
def probability(book,model,source_key,context_key):
    sources={d['key']:i for i,d in enumerate(book['sources'])}
    contexts={d['key']:i for i,d in enumerate(book['contexts'])}
    parent=book['sources'][sources[source_key]]['parent'] if source_key in sources else .5
    if model is None or source_key not in sources or context_key not in contexts:
        return parent
    s=sources[source_key];c=contexts[context_key]
    X,S=design(model['kind'],np.array([s]),np.array([c]),model['z'],model['u'])
    logit=0. if model['absolute'] else np.log(parent/(1-parent))
    logit+=float((X@np.array(model['coefficients']))[0])
    return float(1/(1+np.exp(-logit)))
