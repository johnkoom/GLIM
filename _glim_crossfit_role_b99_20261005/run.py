import core as c
c.verify();start=c.time.perf_counter();bank=c.bank();fit=c.np.isin(bank['doc'],c.FIT);lp=c.lodo(bank)
c.save('FIT_INPUT.json',dict(rows=int(fit.sum()),base_source=str(c.B98/'PARENT_LOGPROBS.npz'),R_LODO_logprob_sha256=c.hashlib.sha256(lp[fit].tobytes()).hexdigest(),FIT_row_identity_sha256=c.hashlib.sha256(c.np.c_[bank['doc'][fit],bank['pos'][fit]].tobytes()).hexdigest(),DIAG_R_sha256=c.hashlib.sha256(bank['base'][~fit].tobytes()).hexdigest(),D_sha256=c.hashlib.sha256(bank['bd'].tobytes()).hexdigest(),D_source='unchanged B96 BANK bd',DIAG_parent_changed=False))
models=[c.fit(kind,bank) for kind in c.KINDS];c.save('MODEL.json',models)
c.save('MODEL_FREEZE.json',dict(files={'MODEL.json':c.sha(c.H/'MODEL.json')},DIAG_quality_computed=False,EVAL_content_read=False))
if not all(m['certified'] for m in models):
    c.save('RESULT.json',dict(status='INCONCLUSIVE_OPTIMIZATION',models_saved=True,DIAG_quality_computed=False))
    raise AssertionError('Models saved before certification; no quality scoring')
result=c.report(models,bank);result['main_internal_seconds']=c.time.perf_counter()-start;c.save('RESULT.json',result)
print(c.json.dumps({k:result[k] for k in ('status','metrics','shared_contrasts','quality_gate','sample_gate','main_internal_seconds')},ensure_ascii=False))
