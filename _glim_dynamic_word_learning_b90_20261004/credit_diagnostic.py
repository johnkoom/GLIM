"""Read-only fixed-model counterfactual credit decomposition; no new fit or gate."""
import core as c
import numpy as np
import math

c.verify();lock=c.load(c.H/'CREDIT_DIAGNOSTIC_LOCK.json')
for e in lock['files']:assert c.sha(e['path'])==e['sha256']
m=c.load(c.H/'MODEL.json')['TRUE'];theta=np.asarray(m['theta']);data=c.unpack(c.H/'EVAL_CACHE.npz');obj=c.Objective(data,m['columns'])
no_program=theta.copy();no_program[8:]=0
positive=theta.copy();positive[8:]=np.maximum(positive[8:],0)
full=obj.evaluate(theta)[2];without=obj.evaluate(no_program)[2];pos=obj.evaluate(positive)[2]
# Add positive program coefficients first, negative coefficients second.
# This is an order-dependent fixed-theta decomposition, not unique attribution.
delta_positive=(pos-without)/math.log(2);delta_negative=(full-pos)/math.log(2)
whole=(full-without)/math.log(2)
assert np.max(np.abs(delta_positive+delta_negative-whole))<1e-12
layers={'all':np.ones(len(full),dtype=bool),'past_only_newsource':data['newsource'],'generated_noncopy_hit':data['generated'],'other_targets':~data['generated'],'newsource_generated_noncopy_hit':data['newgenerated']}
out={'status':'PASS_FIXED_MODEL_CREDIT_DECOMPOSITION','new_fits':0,'gate_or_model_changed':False,'scope':'Fixed TRUE COPY coefficients; add positive program coefficients then negative. Order dependent; not unique causal attribution or novel shared generation.', 'program_theta':theta[8:].tolist(),'decomposition':{name:{'positions':int(mask.sum()),'positive_program_addition_bits':float(delta_positive[mask].sum()),'negative_program_addition_bits':float(delta_negative[mask].sum()),'total_program_increment_bits':float(whole[mask].sum())} for name,mask in layers.items()},'decomposition_max_error':float(np.max(np.abs(delta_positive+delta_negative-whole)))}
c.save('CREDIT_DIAGNOSTIC.json',out);print('FIXED MODEL CREDIT',out['decomposition']['all'],flush=True)
