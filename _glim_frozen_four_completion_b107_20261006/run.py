import core as c
c.verify();start=c.time.perf_counter();models=c.load(c.H/'FROZEN_FOUR_MODEL.json');assert [m['kind'] for m in models]==list(c.KINDS[:4]) and all(m['certified'] for m in models)
with c.np.load(c.H/'FROZEN_FOUR_FIT_PREDICTIONS.npz') as z:fitpred={k:z[k].copy() for k in z.files}
c.save('MODEL.json',models);c.save_npz('FIT_PREDICTIONS.npz',**fitpred)
raw=c.dataset(True);d=c.compile_data(raw,True);meta={'FIT_SHUFFLE':dict(seconds=d['compile_seconds'],bytes=d['bytes'],nnz=int(d['V'].nnz),rows=d['n']),'FIT_TRUE_inherited_from_B106':True}
c.save('COMPILE_METADATA.json',meta);fitpred['FIELD_SHUFFLE']=c.fit('FIELD_SHUFFLE',d,models);c.save_npz('FIT_PREDICTIONS.npz',**fitpred);del d,raw;c.gc.collect()
c.save('PROJECTION_METADATA.json',dict(dimensions=c.SIZES,ranks=c.RANKS,score_nodes=c.DIM,NULL='per operator state125'))
freeze=dict(model_sha256=c.sha(c.H/'MODEL.json'),all_five_certified=all(m['certified'] for m in models),fit_updates=1,inherited_fit_models=4,reselection=False,lambda_value=1,initial='SHUFFLE zero; four completed parent models byte-frozen',DIAG_started=False,parent_model_snapshot_sha256=c.sha(c.H/'FROZEN_FOUR_MODEL.json'))
c.save('MODEL_FREEZE.json',freeze)
if not freeze['all_five_certified']:
 c.save('RESULT.json',dict(status='INCONCLUSIVE_OPTIMIZATION',quality_gate=None,fit_updates=1,inherited_fit_models=4,DIAG_scored=False));print('INCONCLUSIVE_OPTIMIZATION');raise SystemExit(0)
raw=c.dataset(False);pred={};freeze['DIAG_started']=True;c.save('MODEL_FREEZE.json',freeze)
for shuffled in (False,True):
 d=c.compile_data(raw,shuffled);meta['DIAG_SHUFFLE' if shuffled else 'DIAG_TRUE']=dict(seconds=d['compile_seconds'],bytes=d['bytes'],nnz=int(d['V'].nnz),rows=d['n'])
 if not shuffled:pred['FIXED']=c.objective(c.np.zeros(37),'GLOBAL_OPERATOR',d,True)[2]
 for model in models:
  if (model['kind']=='FIELD_SHUFFLE')!=shuffled:continue
  pred[model['kind']]=c.objective(c.np.array(model['parameters']),model['kind'],d,True)[2]
 del d;c.gc.collect()
c.save_npz('DIAG_PREDICTIONS.npz',**pred);result=c.report(pred,raw);result.update(fit_updates=1,inherited_fit_models=4,total_model_fits=5,main_internal_seconds=c.time.perf_counter()-start,model_sha256=c.sha(c.H/'MODEL.json'),parent_model_snapshot_sha256=c.sha(c.H/'FROZEN_FOUR_MODEL.json'))
c.save('RESULT.json',result);c.save('COMPILE_METADATA.json',meta);print(c.json.dumps({k:result[k] for k in ('status','quality_gate','main_internal_seconds')}))
