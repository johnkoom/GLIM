import core as c
c.verify();start=c.time.perf_counter();source=c.ROOT/'_glim_joint_completion_b102_20261005'
models=c.load(source/'MODEL.json');proof=c.load(source/'AUDIT.json')
assert proof['all_five_rawgradient_certified'] and proof['status']=='PASS_RESOURCE_INCONCLUSIVE_FIT_SCOPE'
assert all(m['certified'] and m['max_abs_gradient']<=.001 for m in models)
assert c.load(source/'MODEL_FREEZE.json')['model_sha256']==c.sha(source/'MODEL.json')
(c.H/'MODEL.json').write_bytes((source/'MODEL.json').read_bytes())
c.save('MODEL_FREEZE.json',dict(model_sha256=c.sha(c.H/'MODEL.json'),source_model_sha256=c.sha(source/'MODEL.json'),fit_updates=0,reselection=False,EVAL_content_read=False,DIAG_quality_computed=False))
bank=c.a.c.bank();diag=c.np.isin(bank['doc'],c.DIAG)
with c.np.load(c.B100/'FEATURES.npz') as z:features={k:z[k] for k in ('joint','shuffle','gate')}
pred={};extra={};meta={}
raw=c.raw_data(bank,features,diag,False);d=c.compile_data(raw);del raw;c.gc.collect();meta['DIAG_TRUE']=dict(seconds=d['compile_seconds'],bytes=c.footprint(d),score_nnz=int(d['Z'].nnz))
for model in models:
    if model['kind']=='JOINT_SHUFFLE':continue
    _,_,lp,stats=c.objective(c.np.array(model['parameters']),model['kind'],d,True);pred[model['kind']]=lp;extra[model['kind']]=stats
joint=next(m for m in models if m['kind']=='JOINT')
for mode in ('SELECT_ONLY','MASS_ONLY'):pred[mode],extra[mode]=c.intervention(c.np.array(joint['parameters']),d,mode)
del d;c.gc.collect();raw=c.raw_data(bank,features,diag,False,True);d=c.compile_data(raw);del raw;c.gc.collect();meta['DIAG_SHUFFLE']=dict(seconds=d['compile_seconds'],bytes=c.footprint(d),score_nnz=int(d['Z'].nnz))
m=next(m for m in models if m['kind']=='JOINT_SHUFFLE');_,_,lp,stats=c.objective(c.np.array(m['parameters']),m['kind'],d,True);pred[m['kind']]=lp;extra[m['kind']]=stats;del d,features;c.gc.collect()
result=c.report(pred,extra,bank);result['main_internal_seconds']=c.time.perf_counter()-start;result['fit_updates']=0;result['frozen_source_model_sha256']=c.sha(source/'MODEL.json');result['model_reselection']=False
c.save('COMPILE_METADATA.json',meta);c.save('RESULT.json',result)
print(c.json.dumps({k:result[k] for k in ('status','quality_gate','selection_gate','main_internal_seconds')},ensure_ascii=False))
