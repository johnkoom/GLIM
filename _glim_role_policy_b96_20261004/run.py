import core as c
c.verify();started=c.time.perf_counter()
parent,raw,D,n=c.fresh_parent()
c.save('FIT_BOUNDARY.json',{str(k):v for k,v in D.items()})
import pickle
with (c.H/'FIT_PARENT.pkl').open('wb') as file:pickle.dump(raw,file,protocol=5)
c.save('FIT_PARENT_METADATA.json',dict(FIT_docs=c.FIT,DIAG_docs=c.DIAG,FIT_symbols=n,parent_training='FIT in-sample; no DIAG count',
                                     layers={name:len(values) for name,values in raw.items()}))
bank=c.make_bank(parent,D);models=[]
for kind in ('SHARED','FIXED','DISTANCE_ONLY','COPY_ONLY'):models.append(c.fit(kind,bank))
c.save('MODEL.json',models)
c.save('MODEL_FREEZE.json',dict(files={name:c.sha(c.H/name) for name in ('MODEL.json','FIT_BOUNDARY.json','FIT_PARENT.pkl','BANK.npz')},
                               DIAG_quality_computed=False,EVAL_content_read=False))
if not all(m['certified'] for m in models):
    c.save('RESULT.json',dict(status='INCONCLUSIVE_OPTIMIZATION',models_saved=True,DIAG_quality_computed=False,EVAL_content_read=False))
    raise AssertionError('Preserved all models before convergence assertion; no quality verdict')
result=c.report(models,bank);result['main_internal_seconds']=c.time.perf_counter()-started
c.save('RESULT.json',result);print(c.json.dumps(result,ensure_ascii=False))
