import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,ast,json,time,hashlib
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'_glim_joint_relation_learning_core_20261011'))
from solver import CertifiedObjective
start=json.loads((H/'START.json').read_text())
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
t=time.perf_counter()
source=H.parent/'_glim_joint_relation_learning_core_20261011'/'check.py'
tree=ast.parse(source.read_text(encoding='utf-8'));prefix=[]
for node in tree.body:
    if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='obj' for x in node.targets):break
    prefix.append(node)
assert len(prefix)<len(tree.body)
ns={'__file__':str(H/'check.py'),'__name__':'frozen_data_preparation'}
exec(compile(ast.Module(body=prefix,type_ignores=[]),str(source),'exec'),ns)
native=CertifiedObjective(ns['native']);reference=CertifiedObjective(ns['reference'])
hessian_error=0.;original_error=0.;gradient_error=0.
for theta in [np.zeros(12),np.array([.25 if k%2==0 else -.25 for k in range(12)])]:
    value,g,h=native.derivatives(theta);ov,og=native.value_gradient(theta)
    original_error=max(original_error,abs(value+native.constant-ov));gradient_error=max(gradient_error,float(max(abs(g-og))))
    assert original_error<1e-10 and gradient_error<1e-10
    assert np.linalg.eigvalsh(h).min()>.999999
    for k in range(12):
        plus=theta.copy();minus=theta.copy();plus[k]+=1e-5;minus[k]-=1e-5
        fd=(native.value_gradient(plus)[1]-native.value_gradient(minus)[1])/(2e-5)
        error=float(max(abs(fd-h[:,k])));hessian_error=max(hessian_error,error)
        assert error<1e-7
fits={}
for name,obj in [('native',native),('unicode',reference)]:
    with (H/f'ITERATIONS_{name.upper()}.jsonl').open('x',encoding='utf-8') as log:
        def checkpoint(state):log.write(json.dumps(state,ensure_ascii=False)+'\n');log.flush()
        fit=obj.solve(checkpoint)
    with (H/f'FIT_{name.upper()}.json').open('x',encoding='utf-8') as f:json.dump(fit,f,ensure_ascii=False,indent=2)
    fits[name]=fit
    assert fit['optimizer_success'] and fit['convex_box_gap_nat']<1e-5
    assert fit['full_objective']<fit['initial_objective']
diff=max(abs(a-b) for a,b in zip(fits['native']['theta'],fits['unicode']['theta']))
odiff=abs(fits['native']['full_objective']-fits['unicode']['full_objective'])
assert diff<1e-5 and odiff<1e-8
result={'verdict':'PASS_CERTIFICATE_CONTROLLED_FULL_LIKELIHOOD_LEARNING_CORE','fits':fits,'maximum_coefficient_difference':diff,'objective_difference':odiff,'maximum_hessian_finite_difference_error':hessian_error,'maximum_original_objective_difference':original_error,'maximum_original_gradient_difference':gradient_error,'original_data_model_ridge_bounds_gate_unchanged':True,'fit_diagnostics_saved_before_validation':True,'old_failure_preserved':True,'old_failure_numerics_recovered':False,'natural_raw_documents_read':0,'natural_quality_measured':False,'parent_fit_calls':0,'seconds_child':time.perf_counter()-t}
with (H/'MODEL.json').open('x',encoding='utf-8') as f:json.dump({'theta':fits['native']['theta'],'ridge':1.,'bounds':[-2,2],'weighted_math_observations':72},f,ensure_ascii=False,indent=2)
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
