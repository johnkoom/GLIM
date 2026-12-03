import core as c
c.verify();start=c.time.perf_counter();bank=c.c.bank();features=c.build_features(bank)
models=[c.fit(kind,bank,features) for kind in c.KINDS];c.save('MODEL.json',models)
c.save('MODEL_FREEZE.json',dict(model_sha256=c.sha(c.H/'MODEL.json'),feature_sha256=c.sha(c.H/'FEATURES.npz'),DIAG_quality_computed=False,EVAL_content_read=False))
if not all(m['certified'] for m in models):
    c.save('RESULT.json',dict(status='INCONCLUSIVE_OPTIMIZATION',models_saved=True,DIAG_quality_computed=False));print('INCONCLUSIVE_OPTIMIZATION: no DIAG scoring')
else:
    result=c.report(models,bank,features);result['main_internal_seconds']=c.time.perf_counter()-start;c.save('RESULT.json',result)
    print(c.json.dumps({k:result[k] for k in ('status','metrics','quality_gate','main_internal_seconds')},ensure_ascii=False))
