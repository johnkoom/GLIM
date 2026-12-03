import core as k
import numpy as np
k.verify();assert k.read(k.H/'REPRODUCTION.json')['status']=='PASS_REPRODUCED_STOPPING_CAUSE'
model=k.read(k.B85/'MODEL.json');split=k.read(k.B85/'FIT_SPLIT.json');records=k.read(k.old.B77/'TRAIN_RECORDS.json');fit=[records[i] for i in split['FIT_indices']]
ca=k.old.cache(fit,model['base'],model['vocab']);b,a,v,pri=k.sources(model,fit);g=k.groups(model,b,a,v,np.random.default_rng(8601).permutation(model['c']).tolist())['NONE_MASS'];ca=k.old.subset(ca,v);pri=pri[v];D=pri.shape[1]
fun,ref=k.centered_function(g,pri,ca,16,4,True);raw=k.read(k.H/'ORIGINAL_NONE_MASS_ATTEMPT.json');constants=[];graderrors=[];fderrors=[]
for t in (np.zeros(16),np.linspace(-.6,.6,16),np.asarray(raw['parameters'])):
    value,grad=fun(t);ov,og=k.objective(np.repeat(t,D-1),g,pri,ca,16,0);og=og.reshape(16,D-1).sum(axis=1)+4*t;ov+=2*float(np.sum(t*t))
    constants.append(float(ov-value));graderrors.append(float(np.max(abs(og-grad))))
    for j in range(16):
        hi=t.copy();lo=t.copy();hi[j]+=1e-5;lo[j]-=1e-5;fd=(fun(hi)[0]-fun(lo)[0])/2e-5
        fderrors.append(float(abs(fd-grad[j])))
assert max(constants)-min(constants)<1e-8 and max(graderrors)==0 and max(fderrors)<1e-5
k.CURRENT_ARM='NONE_MASS';theta,cert=k.fit_mass(g,pri,ca,16)
k.write('CENTERED_NONE_MASS_MODEL.json',dict(theta=theta.tolist(),certificate=cert,FIT_only=True))
k.write('NUMERICAL_SMOKE.json',dict(status='PASS',original_gradient=raw['max_abs_gradient'],centered_gradient=cert['max_abs_gradient'],
    original_stop_message=raw['message'],centered_stop_message=cert['message'],unchanged_optimizer_options=True,
    original_minus_centered_constant_range=max(constants)-min(constants),centered_gradient_max_difference=max(graderrors),
    finite_difference_max_error=max(fderrors),same_ridge_classes_data_iterations_and_stationarity=True,no_EVAL_scores=True))
print('NUMERICAL SMOKE PASS',raw['max_abs_gradient'],cert['max_abs_gradient'])
