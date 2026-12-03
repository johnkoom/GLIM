import core as c
c.verify();start=c.time.perf_counter();bank=c.a.c.bank();c.equivalence_before_fit(bank)
with c.np.load(c.B100/'FEATURES.npz') as z:features={k:z[k] for k in ('joint','shuffle','gate')}
fit=c.np.isin(bank['doc'],c.FIT);compiled_metadata={};models=[]
raw=c.raw_data(bank,features,fit,True);d=c.compile_data(raw);del raw;c.gc.collect();compiled_metadata['FIT_TRUE']=dict(seconds=d['compile_seconds'],bytes=c.footprint(d),score_nnz=int(d['Z'].nnz))
for kind in ('JOINT','PAIR_ONLY','ADDITIVE','CONTEXT_GATE_ONLY'):models.append(c.fit(kind,d))
del d;c.gc.collect()
raw=c.raw_data(bank,features,fit,True,True);d=c.compile_data(raw);del raw;c.gc.collect();compiled_metadata['FIT_SHUFFLE']=dict(seconds=d['compile_seconds'],bytes=c.footprint(d),score_nnz=int(d['Z'].nnz));models.append(c.fit('JOINT_SHUFFLE',d));del d;c.gc.collect()
models=sorted(models,key=lambda m:c.KINDS.index(m['kind']));c.save('MODEL.json',models);c.save('COMPILE_METADATA.json',compiled_metadata)
c.save('MODEL_FREEZE.json',dict(model_sha256=c.sha(c.H/'MODEL.json'),DIAG_quality_computed=False,EVAL_content_read=False))
if not all(m['certified'] for m in models):
    c.save('RESULT.json',dict(status='INCONCLUSIVE_OPTIMIZATION',models_saved=True,DIAG_quality_computed=False,main_internal_seconds=c.time.perf_counter()-start));print('INCONCLUSIVE_OPTIMIZATION; all models saved, no DIAG')
else:
    diag=~fit;pred={};extra={};raw=c.raw_data(bank,features,diag,False);d=c.compile_data(raw);del raw;c.gc.collect();compiled_metadata['DIAG_TRUE']=dict(seconds=d['compile_seconds'],bytes=c.footprint(d),score_nnz=int(d['Z'].nnz))
    for model in models:
        if model['kind']=='JOINT_SHUFFLE':continue
        _,_,lp,stats=c.objective(c.np.array(model['parameters']),model['kind'],d,True);pred[model['kind']]=lp;extra[model['kind']]=stats
    joint=next(m for m in models if m['kind']=='JOINT')
    for mode in ('SELECT_ONLY','MASS_ONLY'):pred[mode],extra[mode]=c.intervention(c.np.array(joint['parameters']),d,mode)
    del d;c.gc.collect();raw=c.raw_data(bank,features,diag,False,True);d=c.compile_data(raw);del raw;c.gc.collect();compiled_metadata['DIAG_SHUFFLE']=dict(seconds=d['compile_seconds'],bytes=c.footprint(d),score_nnz=int(d['Z'].nnz))
    m=next(m for m in models if m['kind']=='JOINT_SHUFFLE');_,_,lp,stats=c.objective(c.np.array(m['parameters']),m['kind'],d,True);pred[m['kind']]=lp;extra[m['kind']]=stats;del d,features;c.gc.collect()
    result=c.report(pred,extra,bank);result['main_internal_seconds']=c.time.perf_counter()-start;c.save('COMPILE_METADATA.json',compiled_metadata);c.save('RESULT.json',result)
    print(c.json.dumps({k:result[k] for k in ('status','quality_gate','selection_gate','main_internal_seconds')},ensure_ascii=False))
