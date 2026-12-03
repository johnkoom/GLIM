import core as c
c.verify();start=c.time.perf_counter();raw=c.dataset(True);meta={};models=[];fitpred={}
for shuffled in (False,True):
    d=c.compile_data(raw,shuffled);meta['FIT_SHUFFLE' if shuffled else 'FIT_TRUE']=dict(seconds=d['compile_seconds'],bytes=d['bytes'],nnz=int(d['V'].nnz),rows=d['n'])
    c.save('COMPILE_METADATA.json',meta)
    for kind in c.KINDS:
        if (kind=='FIELD_SHUFFLE')!=shuffled:continue
        fitpred[kind]=c.fit(kind,d,models);c.save_npz('FIT_PREDICTIONS.npz',**fitpred)
    del d;c.gc.collect()
c.save('COMPILE_METADATA.json',meta);c.save('PROJECTION_METADATA.json',dict(dimensions=c.SIZES,ranks=c.RANKS,score_nodes=c.DIM,NULL='per operator state125',prior='actual combined score fixed-valid conditional variance / (2*FIT_rows); lambda1, differs in weighting and scale from B100'))
c.save('MODEL_FREEZE.json',dict(model_sha256=c.sha(c.H/'MODEL.json'),all_five_certified=all(m['certified'] for m in models),fit_updates=5,reselection=False,lambda_value=1,initial='zero',DIAG_started=False))
if not all(m['certified'] for m in models):
    c.save('RESULT.json',dict(status='INCONCLUSIVE_OPTIMIZATION',quality_gate=None,fit_updates=5,DIAG_scored=False,scope='Fit completion criterion failed; no quality claim'));print('INCONCLUSIVE_OPTIMIZATION');raise SystemExit(0)
del raw;c.gc.collect();raw=c.dataset(False);pred={};freeze=c.load(c.H/'MODEL_FREEZE.json');freeze['DIAG_started']=True;c.save('MODEL_FREEZE.json',freeze)
for shuffled in (False,True):
    d=c.compile_data(raw,shuffled);meta['DIAG_SHUFFLE' if shuffled else 'DIAG_TRUE']=dict(seconds=d['compile_seconds'],bytes=d['bytes'],nnz=int(d['V'].nnz),rows=d['n'])
    if not shuffled:pred['FIXED']=c.objective(c.np.zeros(c.SIZES['GLOBAL_OPERATOR']),'GLOBAL_OPERATOR',d,True)[2]
    for model in models:
        if (model['kind']=='FIELD_SHUFFLE')!=shuffled:continue
        pred[model['kind']]=c.objective(c.np.array(model['parameters']),model['kind'],d,True)[2]
    del d;c.gc.collect()
c.save_npz('DIAG_PREDICTIONS.npz',**pred);result=c.report(pred,raw);result['main_internal_seconds']=c.time.perf_counter()-start;result['model_sha256']=c.sha(c.H/'MODEL.json');c.save('RESULT.json',result);c.save('COMPILE_METADATA.json',meta);print(c.json.dumps({k:result[k] for k in ('status','quality_gate','main_internal_seconds')}))
