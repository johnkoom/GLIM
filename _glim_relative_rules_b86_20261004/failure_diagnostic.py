"""Fixed-parameter FIT-only checks after certification failure; no optimization."""
import core as k
import numpy as np,math,ast
k.verify()
lock=k.read(k.H/'DIAGNOSTIC_LOCK.json')
for e in lock['files']:assert k.sha(e['path'])==e['sha256'],e['path']
assert not (k.H/'MODEL.json').exists() and not (k.H/'TRAIN_FREEZE.json').exists() and not (k.H/'RESULT.json').exists()
model=k.read(k.B85/'MODEL.json');split=k.read(k.B85/'FIT_SPLIT.json');records=k.read(k.old.B77/'TRAIN_RECORDS.json')
fit=[records[i] for i in split['FIT_indices']];ca=k.old.cache(fit,model['base'],model['vocab']);b,a,v,pri=k.sources(model,fit)
g=k.groups(model,b,a,v,np.random.default_rng(8601).permutation(model['c']).tolist())['NONE_MASS'];ca=k.old.subset(ca,v);pri=pri[v];D=pri.shape[1]
def fun(t):
    val,grad=k.objective(np.repeat(t,D-1),g,pri,ca,16,0)
    return val+2*float((t*t).sum()),grad.reshape(16,D-1).sum(axis=1)+4*t
errors=[];points=[]
for t in (np.zeros(16),np.linspace(-.6,.6,16)):
    value,grad=fun(t)
    for j in range(16):
        hi=t.copy();lo=t.copy();hi[j]+=1e-4;lo[j]-=1e-4
        fd=(fun(hi)[0]-fun(lo)[0])/2e-4;err=abs(fd-grad[j]);errors.append(float(err));assert err<2e-5
    # Independent scalar known-word/char mixture under one mass shift.
    logtotal=0.;maxerr=0.
    weights=k.action_weights(np.tile(t[:,None],(1,D-1)),g,pri)
    batch=k.logs(np.tile(t[:,None],(1,D-1)),g,pri,ca)
    for i in range(len(g)):
        Z=float(pri[i,0]+(1-pri[i,0])*math.exp(t[g[i]]))
        p=float(pri[i,0])/Z*math.exp(ca['lp0'][i])
        if ca['cat'][i]>0:p+=float(pri[i,ca['cat'][i]])*math.exp(t[g[i]])/Z*math.exp(ca['lb'][i])
        lp=math.log(p);logtotal+=lp;maxerr=max(maxerr,abs(lp-batch[i]))
    assert maxerr<1e-12 and abs(value-(-logtotal+2*sum(t*t)))<1e-7
    points.append(dict(parameter_min=float(t.min()),parameter_max=float(t.max()),objective=value,max_scalar_logprob_error=float(maxerr)))
# Do not claim the failed solver's lost final parameters or gradient were recovered.
# Verify the repair changes only fit_mass diagnostic recording before assertion.
original=ast.parse((k.H/'core.py').read_text(encoding='utf8'));patched=ast.parse((k.H/'core_v2.py').read_text(encoding='utf8'))
for tree in (original,patched):
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name=='fit_mass':
            node.body=[statement for statement in node.body if not (
                isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call) and
                ast.unparse(statement.value.func)=='write' and statement.value.args and
                isinstance(statement.value.args[0],ast.Constant) and statement.value.args[0].value=='NONE_MASS_FIT_ATTEMPT.json')]
assert ast.dump(original)==ast.dump(patched)
for e in lock['files']:assert k.sha(e['path'])==e['sha256'],e['path']
k.write('FAILURE_DIAGNOSTIC.json',dict(status='PASS_FIXED_PARAMETER_CHECKS',FIT_eligible_rows=int(v.sum()),
    mass_gradient_max_finite_difference_error=max(errors),scalar_probability_and_objective=points,
    no_fit_or_solver_restart=True,missing_failed_final_parameters_and_gradient=True,
    actual_solver_stopping_cause_unconfirmed=True,
    math_gradient_bug_not_found_at_checked_parameters=True,
    logging_patch_AST_equivalent_except_preserved_attempt_record=True,
    natural_logging_patch_not_executed=True))
print('FIXED PARAMETER DIAGNOSTIC PASS',max(errors))
