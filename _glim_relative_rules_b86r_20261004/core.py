"""B86 unchanged likelihood; centered numerical objective and preassert checkpoints."""
import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import importlib.util,json,hashlib,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
H=Path(__file__).resolve().parent;R=H.parent;B86=R/'_glim_relative_rules_b86_20261004'
s=importlib.util.spec_from_file_location('b86_original_math',B86/'core.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
old=base.old;B85=base.B85;ARMS=base.ARMS;COUNTS=base.COUNTS
sources=base.sources;groups=base.groups;logs=base.logs;predict=base.predict;objective=base.objective;action_weights=base.action_weights
CURRENT_ARM='NUMERICAL_SMOKE'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for e in read(H/'REPAIR_LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
    for e in read(B86/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']

def centered_function(g,prior,ca,G,ridge=4,mass=False):
    D=prior.shape[1];ref=logs(np.zeros((1,D-1)),np.zeros(len(g),int),prior,ca)
    def fun(x):
        theta=np.tile(x[:,None],(1,D-1)) if mass else x.reshape(G,D-1)
        _,grad=objective(theta.ravel(),g,prior,ca,G,0 if mass else ridge)
        ll=logs(theta,g,prior,ca)
        penalty=.5*ridge*float(np.sum(x*x))
        if mass:grad=grad.reshape(G,D-1).sum(axis=1)+ridge*x
        # Same objective minus the constant parent loss, evaluated per row.
        return -float(np.sum(ll-ref))+penalty,grad
    return fun,ref

def fit_impl(g,prior,ca,G,ridge=4,mass=False):
    D=prior.shape[1];fun,ref=centered_function(g,prior,ca,G,ridge,mass)
    trace=[]
    def callback(x):
        val,grad=fun(x);trace.append(dict(iteration=len(trace)+1,centered_objective=float(val),max_abs_gradient=float(np.max(abs(grad)))))
    result=minimize(fun,np.zeros(G if mass else G*(D-1)),jac=True,method='L-BFGS-B',callback=callback,
                    options=dict(maxiter=200,maxfun=10000,maxls=30,ftol=1e-12,gtol=1e-6))
    value,grad=fun(result.x);err=float(np.max(abs(grad)))
    theta=np.tile(result.x[:,None],(1,D-1)) if mass else result.x.reshape(G,D-1)
    cert=dict(iterations=int(result.nit),calls=int(result.nfev),centered_objective=float(value),
        objective=float(value-ref.sum()),parent_constant_loss=float(-ref.sum()),
        max_abs_gradient=err,local_stationarity_only=True,optimizer_success=bool(result.success),message=str(result.message))
    write('FIT_ATTEMPT_'+CURRENT_ARM+'.json',dict(theta=theta.tolist(),certificate=cert,trace=trace,
        all_parameters_and_gradients_finite=bool(np.all(np.isfinite(result.x)) and np.all(np.isfinite(grad))),
        gradient=grad.tolist(),FITS_ONLY=True))
    assert np.all(np.isfinite(result.x)) and np.all(np.isfinite(grad)) and err<=.001,cert
    write('FIT_CHECKPOINT_'+CURRENT_ARM+'.json',dict(theta=theta.tolist(),certificate=cert,stationarity_PASS=True))
    return theta,cert

def fit(g,prior,ca,G,ridge=4):return fit_impl(g,prior,ca,G,ridge,False)
def fit_mass(g,prior,ca,G):return fit_impl(g,prior,ca,G,4,True)
