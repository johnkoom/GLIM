import core as c
import json,time
c.verify();tick=time.perf_counter();g,conf,train,valid=c.previous.prior.data();common=time.perf_counter()-tick
original=c.load(c.PREV/'MODEL.json');compiled={name:c.compile_model(m) for name,m in original.items()}
c.save('COMPILED.json',compiled);compiled_sha=c.sha(c.H/'COMPILED.json');models=c.load(c.H/'COMPILED.json')
with c.np.load(c.ROOT/'_glim_parent_excluded_credit_b128_20261007'/'CREDIT_PRIORS.npz') as z:cb=z['confirm']
with c.np.load(c.ROOT/'_glim_frozen_conf_credit_b136_20261007'/'EVIDENCE.npz') as z:
    assert c.np.array_equal(z['rows'],c.np.array([[conf[i][0],conf[i][1],conf[i][2]] for i in valid['idx']]))
    gv=z['q'][:,0];joint=z['q'][:,2]
source=c.load(c.PREV/'SOURCE_CONTROL.json')
qs=[valid['q'],gv,joint,c.f.full_q(source,valid)];branches={}
for name in ['WHOLE_V']+c.ARMS:v,branches[name]=c.q(models[name],valid);qs.append(v)
assert c.np.array_equal(qs[5],qs[8])
prob=c.np.column_stack([c.previous.full_probs(v,valid,cb) for v in qs]);docs=c.np.array([r[0] for r in conf])
outside=c.np.ones(len(conf),dtype=bool);outside[valid['idx']]=False
assert c.np.array_equal(prob[outside],c.np.tile(prob[outside,0,None],(1,9)))
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=prob,rows=c.np.array([[r[0],r[1],r[2]] for r in conf]))
c.np.savez_compressed(c.H/'ROUTES.npz',**branches)
dense,dr=c.dense([models[n] for n in ['WHOLE_V']+c.ARMS],valid['words'][:2]);c.np.savez_compressed(c.H/'UNIFORM_DENSE.npz',probability=dense)
c.save('DENSE_INPUTS.json',{'words':valid['words'][:2],'routes':dr,'natural_R_dense':False})
c.save('ZERO_CHECKS.json',c.zero_checks(valid['words'][0]))
# Same 32 PROP rows, with source-load and cold setup included in both readers.
d=c.previous.subset(train,c.np.arange(32));old_times=[];new_times=[];errors=[];old_routes=[];new_routes=[]
for repeat in range(3):
    t=time.perf_counter();c.old.address.cache_clear();raw=c.load(c.PREV/'MODEL.json')['PREFIX_REL_TRUE'];oq,ob=c.previous.forest_q(raw,d);old_times.append(time.perf_counter()-t)
    t=time.perf_counter();c.old.address.cache_clear();raw=c.load(c.PREV/'MODEL.json')['PREFIX_REL_TRUE'];m=c.compile_model(raw)
    path=c.H/f'BENCH_COMPILED_{repeat}.json';assert not path.exists();path.write_text(json.dumps(m,ensure_ascii=False),encoding='utf-8');m=c.load(path)
    nq,nb=c.q(m,d);new_times.append(time.perf_counter()-t)
    assert c.np.array_equal(ob,nb);e=float(c.np.max(c.np.abs(c.np.log2(oq/nq))));assert e<1e-12
    errors.append(e);old_routes.append(ob);new_routes.append(nb)
c.np.savez_compressed(c.H/'BENCH_ROUTES.npz',old=c.np.array(old_routes),compiled=c.np.array(new_routes),indices=c.np.arange(32))
bench={'scope':'32 PROP rows / 19 C output coordinates / primary frozen model','repeats':3,'old_cold_seconds':old_times,'compiled_cold_seconds':new_times,
    'old_median':float(c.np.median(old_times)),'compiled_median':float(c.np.median(new_times)),
    'source_load_transform_compile_store_reload_read_included':True,'common_data_and_codec_setup_seconds':common,
    'max_log2_equivalence_error':max(errors),'input_target_blind_routes_equal':True,
    'original_primary_condition_bank_size':len(raw['nodes'][0]['conditions']),'compiled_primary_unique_conditions':len(m['predicates']),
    'source_MODEL_json_bytes':(c.PREV/'MODEL.json').stat().st_size,'compiled_all_five_json_bytes':(c.H/'COMPILED.json').stat().st_size,
    'compiled_primary_json_bytes':path.stat().st_size,'whole_LM_or_energy_cost_measured':False}
c.save('BENCHMARK.json',bench)
score=c.previous.quality(prob,docs);has_split=any('condition' in n['tree'] for n in original['PREFIX_REL_TRUE']['nodes'])
score.update(status='PRODUCTION_RESULT_AUDIT_PENDING',proposed_verdict='LIMITED_FROZEN_FOREST_SIGNAL' if score['numerical_quality_gate'] and has_split else 'NO_GAIN_IN_FROZEN_FOREST_SCOPE',
    had_input_split=has_split,
    source_B137_MODEL_sha256=c.sha(c.PREV/'MODEL.json'),compiled_sha256=compiled_sha,new_learning_fits=0,new_adoptions=0,
    B_scored=False,independent_final_test=False,outside_eligible_exact_BASE=True,natural_R_dense=False,
    B137_original_status_preserved='TERMINAL_TIME_LIMIT_WITH_PARTIAL_AUDIT',seconds_internal=time.perf_counter()-tick)
c.save('RESULT.json',score);c.verify();assert c.sha(c.H/'COMPILED.json')==compiled_sha
print(json.dumps({'status':score['status'],'proposed_verdict':score['proposed_verdict'],'bpc':dict(zip(c.NAMES,score['bpc'])),'ci':score['strongest_doc_ci'],'benchmark':bench,'seconds':score['seconds_internal']}))
