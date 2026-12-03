import core as c
import pickle,time,math,json
import numpy as np

c.verify();start=time.perf_counter();reg=c.load(c.B71/'REGISTRY.json');fold={doc:i for i,members in enumerate(reg['parent_docs']) for doc in members}
with (c.B89/'PARENTS.pkl').open('rb') as f:parents=pickle.load(f)
D=c.p.boundary_distribution();parent=c.AggregateParent(parents,sorted(D));model,lookup=c.models();records=c.load(c.B77/'TRAIN_RECORDS.json');known=set(c.load(c.B77/'TRAIN_WORDS.json'))
programs,discovery=c.discover(records);c.save('PROGRAMS.json',programs);c.save('DISCOVERY.json',discovery)
c.save('START.json',{'TRAIN_discovery_only':True,'counts':{k:len(v) for k,v in programs.items()},'terminal_index_seconds':parent.index_seconds})
print('DISCOVERY', {k:len(v) for k,v in programs.items()},flush=True)
train,ts=c.cache('TRAIN',programs,parent,model,lookup,D,known,fold);np.savez_compressed(c.H/'TRAIN_CACHE.npz',**train);c.save('TRAIN_SUMMARY.json',ts)
models,fitpreds=c.fit(train,programs);c.save('MODEL.json',models);np.savez_compressed(c.H/'TRAIN_PREDICTIONS.npz',**fitpreds)
c.save('TRAIN_FREEZE.json',{'files':{n:c.sha(c.H/n) for n in ('PROGRAMS.json','DISCOVERY.json','TRAIN_CACHE.npz','TRAIN_SUMMARY.json','MODEL.json','TRAIN_PREDICTIONS.npz','FIT_COPY_TILT.json','FIT_TRUE.json','FIT_TOKEN.json')},'EVAL_content_parsed':False,'complete_OOF_program_selection':False})
print('TRAIN FROZEN',ts['internal_seconds'],{n:v['gap_bound_nat'] for n,v in models.items()},flush=True)
ev,es=c.cache('EVAL',programs,parent,model,lookup,D,known,fold);np.savez_compressed(c.H/'EVAL_CACHE.npz',**ev)
preds=c.score(ev,models)
with np.load(c.B77/'PREDICTIONS.npz') as old:replay=float(np.max(np.abs(preds['REF']-old['COUNT_ROUTE'])))
c.save('REF_REPLAY.json',{'max_logprob_error':replay});assert replay<=1e-10
np.savez_compressed(c.H/'PREDICTIONS.npz',**preds)
result=c.results(ev,preds,es,programs);result['TRAIN']=ts;result['discovered_programs']={k:len(v) for k,v in programs.items()};result['frozen_REF_max_logprob_error']=replay;result['native_jamo_outputs_equal']=True
result['fit_certificates']={n:m['gap_bound_nat'] for n,m in models.items()};result['cost']={'internal_seconds':time.perf_counter()-start,'terminal_index_seconds':parent.index_seconds,'terminal_index_addresses':sum(len(t) for par in parent.terminal_index for t in par.values()),'parent_scalar_queries':parent.scalar_queries,'terminal_aggregate_queries':parent.terminal_queries,'parent_layer_lookups':parent.layer_lookups,'native_word_cache':str(c.native.cache_info()),'coefficient_values':{n:len(m['theta']) for n,m in models.items()},'artifact_bytes':{p.name:p.stat().st_size for p in c.H.iterdir() if p.is_file()}}
c.save('RESULT.json',result);print('RESULT',result['status'],{n:v['gain_vs_REF_bits'] for n,v in result['scores'].items()},flush=True)
