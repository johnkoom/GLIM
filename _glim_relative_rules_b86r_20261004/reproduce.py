import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import importlib.util,json,hashlib
from pathlib import Path
import numpy as np
h=Path(__file__).resolve().parent;r=h.parent;b86=r/'_glim_relative_rules_b86_20261004'
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for e in read(h/'REPRO_LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
for e in read(b86/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
s=importlib.util.spec_from_file_location('original_b86_basis',b86/'core.py');k=importlib.util.module_from_spec(s);s.loader.exec_module(k)
model=k.read(k.B85/'MODEL.json');split=k.read(k.B85/'FIT_SPLIT.json');records=k.read(k.old.B77/'TRAIN_RECORDS.json');fit=[records[i] for i in split['FIT_indices']]
ca=k.old.cache(fit,model['base'],model['vocab']);b,a,v,pri=k.sources(model,fit);shuffled=np.random.default_rng(8601).permutation(model['c']).tolist();g=k.groups(model,b,a,v,shuffled)['NONE_MASS']
real_minimize=k.minimize;trace=[]
def record_minimize(fun,x0,**kwargs):
    # Callback only observes; objective, options and initial values are unchanged.
    def callback(x):
        value,grad=fun(x);trace.append(dict(iteration=len(trace)+1,objective=float(value),max_abs_gradient=float(np.max(np.abs(grad)))))
    result=real_minimize(fun,x0,callback=callback,**kwargs);value,grad=fun(result.x)
    payload=dict(parameters=result.x.tolist(),objective=float(value),max_abs_gradient=float(np.max(np.abs(grad))),gradient=grad.tolist(),
        iterations=int(result.nit),calls=int(result.nfev),optimizer_success=bool(result.success),message=str(result.message),status=int(result.status),
        all_parameters_and_gradient_finite=bool(np.all(np.isfinite(result.x)) and np.all(np.isfinite(grad))),trace=trace,original_options=kwargs['options'],
        FIT_only=True,no_new_hidden_EVAL_scores=True)
    (h/'ORIGINAL_NONE_MASS_ATTEMPT.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    return result
k.minimize=record_minimize
failed=False
try:k.fit_mass(g,pri[v],k.old.subset(ca,v),16)
except AssertionError:failed=True
attempt=read(h/'ORIGINAL_NONE_MASS_ATTEMPT.json')
assert failed and attempt['max_abs_gradient']>.001 and attempt['all_parameters_and_gradient_finite']
assert 'RELATIVE REDUCTION' in attempt['message']
for e in read(h/'REPRO_LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
(h/'REPRODUCTION.json').write_text(json.dumps(dict(status='PASS_REPRODUCED_STOPPING_CAUSE',original_assertion_reproduced=True,
    large_constant_relative_objective_stop=True,gradient_limit_unchanged=.001,no_evaluation_or_hyperparameter_search=True),indent=2),encoding='utf8')
print(attempt['message'],'gradient',attempt['max_abs_gradient'],'iterations',attempt['iterations'])
