import core as c
c.verify();start=c.time.perf_counter();bank=c.bank();c.equivalence(bank)
models=[]
for kind in ('GATE_ONLY','GATE_SHARED','GATE_FIXED','COPY_ONLY','GATE_FROZEN_B96'):models.append(c.fit(kind,bank))
c.save('MODEL.json',models)
c.save('MODEL_FREEZE.json',dict(files={'MODEL.json':c.sha(c.H/'MODEL.json')},DIAG_quality_computed=False,EVAL_content_read=False))
if not all(m['certified'] for m in models):
    c.save('RESULT.json',dict(status='INCONCLUSIVE_OPTIMIZATION',models_saved=True,DIAG_quality_computed=False))
    raise AssertionError('Models saved; no quality verdict before local convergence certification')
result=c.report(models,bank);result['main_internal_seconds']=c.time.perf_counter()-start;c.save('RESULT.json',result)
print(c.json.dumps(result,ensure_ascii=False))
