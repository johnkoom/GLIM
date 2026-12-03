import core as c
import json,time
c.verify();tick=time.perf_counter();g,conf,train,valid=c.prior.data()
assert len(g)==10668 and len(conf)==10026 and len(train['y'])==2040 and len(valid['y'])==1999
with c.np.load(c.ROOT/'_glim_parent_excluded_credit_b128_20261007'/'CREDIT_PRIORS.npz') as z:cb=z['confirm']
ps,mm=c.old.bank(train['words'],'TRUE');whole,_=c.fit(train['words'],train,'REL','TRUE',ps,mm)
wholemodel=c.whole_model(whole,train);models={};proposals={'WHOLE_V':whole}
for name in c.ARMS:
    kind=name.rsplit('_',1)[1];mode='ABS' if name=='PREFIX_ABS_TRUE' else 'REL';models[name],proposals[name]=c.fit_forest(train,mode,kind)
assert models['PREFIX_REL_TRUE']=={**models['PREFIX_REL_JAMO'],'kind':'TRUE','nodes':[{**m,'kind':'TRUE'} for m in models['PREFIX_REL_JAMO']['nodes']]}
c.save('PROPOSALS.json',proposals);c.save('MODEL.json',{'WHOLE_V':wholemodel,**models})
modelhash=c.sha(c.H/'MODEL.json');model=c.load(c.H/'MODEL.json')
c.save('MODEL_FREEZE.json',{'model_sha256':modelhash,'CONF_scored':False,'B_rows_constructed':False})
with c.np.load(c.ROOT/'_glim_frozen_conf_credit_b136_20261007'/'EVIDENCE.npz') as z:
    assert c.np.array_equal(z['rows'],c.np.array([[conf[i][0],conf[i][1],conf[i][2]] for i in valid['idx']]))
    globalV=z['q'][:,0];frozen=z['q'][:,2]
source=c.f.full_model('SOURCE_FULL',train);c.save('SOURCE_CONTROL.json',source)
qs=[valid['q'],globalV,frozen,c.f.full_q(source,valid)];branches={}
for name in ['WHOLE_V']+c.ARMS:
    q,branches[name]=c.forest_q(model[name],valid);qs.append(q)
assert c.np.array_equal(qs[5],qs[8])
prob=c.np.column_stack([c.full_probs(q,valid,cb) for q in qs]);docs=c.np.array([r[0] for r in conf])
base=prob[:,0];outside=c.np.ones(len(conf),dtype=bool);outside[valid['idx']]=False
assert c.np.array_equal(prob[outside],c.np.tile(base[outside,None],(1,len(c.NAMES))))
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=prob,rows=c.np.array([[r[0],r[1],r[2]] for r in conf]))
c.np.savez_compressed(c.H/'ROUTES.npz',**branches)
dense,routes=c.uniform_dense([model[n] for n in ['WHOLE_V']+c.ARMS],valid['words'][:2]);c.np.savez_compressed(c.H/'UNIFORM_DENSE.npz',probability=dense)
c.save('DENSE_INPUTS.json',{'words':valid['words'][:2],'routes':routes,'uniform_normalized_floor':True,'natural_R_dense':False})
c.save('ZERO_CHECKS.json',c.zero_checks(valid['words'][0]))
leafstats={};splits=fields=fits=0
for name,pp in proposals.items():
    items=[pp] if name=='WHOLE_V' else pp
    fits+=sum(p is not None for p in items);splits+=sum(p['split_evaluations'] for p in items if p);fields+=sum(p['field_loss_evaluations'] for p in items if p)
    if name=='WHOLE_V':continue
    leafstats[name]=[]
    for C,(m,p) in enumerate(zip(model[name]['nodes'],items)):
        leaves=c.old.leaves(m['tree']);ix=c.np.flatnonzero(valid['c']==C);b=branches[name][ix,C]
        leafstats[name].append({'C':C,'address':model[name]['C_addresses'][C],'input_split':bool('condition' in m['tree']),
            'PROP_support':0 if p is None else p['PROP_rows'],'CONF_support':len(ix),
            'fields':[x['field'] for x in leaves],'CONF_leaf_support':c.np.bincount(b,minlength=len(leaves)).tolist(),
            'CONF_gain_vs_BASE':float(c.np.log2(qs[c.NAMES.index(name)][ix]/valid['q'][ix]).sum())})
assert fits<=77 and splits<=160160 and fields<=1281588
score=c.quality(prob,docs);has_split=any(x['input_split'] for x in leafstats['PREFIX_REL_TRUE'])
score.update(schema='glim.b137.result.v1',status='PRODUCTION_RESULT_AUDIT_PENDING',
    proposed_verdict='LIMITED_OUTPUT_NODE_ROLE_SIGNAL' if score['numerical_quality_gate'] and has_split else 'NO_GAIN_IN_OUTPUT_NODE_ROLE_SCOPE',
    had_input_split=has_split,new_natural_condition_fit_units=fits,PROP_split_evaluations=splits,PROP_field_loss_evaluations=fields,
    raw_symbols=20694,PROP_eligible=2040,CONF_eligible=1999,CONF_all_symbols=10026,
    TRUE_JAMO_independent_fit_equal=True,outside_eligible_exact_BASE=True,
    new_natural_parent_fits=0,deterministic_exact_SOURCE_control_reconstructions=1,
    B_rows_constructed=False,B_scored=False,CONF_prefix_selection=False,new_adoptions=0,
    all_legal_uniform_outputs_checked=2*11172*5,independent_final_test=False,full_OOF=False,
    native_exclusive_quality_proven=False,whole_LM_cost_advantage_measured=False,
    stage2_percent=83,ultimate_goal_percent=0,whole_goal_status='active',seconds_internal=time.perf_counter()-tick)
c.save('LEAF_ACCOUNT.json',leafstats);c.save('RESULT.json',score);c.verify();assert c.sha(c.H/'MODEL.json')==modelhash
print(json.dumps({'status':score['status'],'proposed_verdict':score['proposed_verdict'],'bpc':dict(zip(c.NAMES,score['bpc'])),'ci':score['strongest_doc_ci'],'fits':fits,'splits':splits,'fields':fields,'seconds':score['seconds_internal']}))
