import core as c
import gc

c.verify();start=c.time.perf_counter();programs,models,discovery,ids,radix,pairs,known=c.parts()
c.save('INPUT_FREEZE_CHECK.json',{'B91_model_unchanged':True,'new_fit':False,'new_program_selection':False,'all_TRAIN_past_pairs':len(pairs),'exposed_development_EVAL':True,'library_threads':c.threadpool_info()})
D=c.p.boundary_distribution();model,lookup=c.old.b.models()
with (c.B89/'PARENTS.pkl').open('rb') as f:raw=c.pickle.load(f)
parent=c.old.b.AggregateParent(raw,sorted(D));reg=c.load(c.B71/'REGISTRY.json');fold={d:i for i,docs in enumerate(reg['parent_docs']) for d in docs}
adapter=c.Adapter();original_execute=c.old.execute
try:
    c.old.execute=adapter
    data,summary=c.old.cache('EVAL',programs,parent,model,lookup,D,known,fold,ids,radix,pairs,discovery)
finally:c.old.execute=original_execute
c.np.savez_compressed(c.H/'EVAL_CACHE.npz',**data);c.save('EVAL_SUMMARY.json',summary)
c.save('CACHE_COMPLETION.json',{'internal_seconds':c.time.perf_counter()-start,'native_program_batch_generations':adapter.batch_generations,'execute_feature_calls':adapter.calls,'native_build_seconds':adapter.engine.build_seconds,'engine_memory':adapter.engine.memory(),'actual_target_path_max_logprob_error':summary['base_joint_max_error'],'all_row_native_Unicode_reference_checked':True})
print('CACHE COMPLETE',summary['internal_seconds'],'entries',summary['entries'],'generated',summary['layer_counts']['generated'],flush=True)
preds=c.old.scores(data,models);c.np.savez_compressed(c.H/'PREDICTIONS.npz',**preds)
replay={}
with c.np.load(c.B77/'PREDICTIONS.npz') as f:replay['REF']=float(c.np.max(c.np.abs(preds['REF']-f['COUNT_ROUTE'])))
with c.np.load(c.B90/'PREDICTIONS.npz') as f:replay['COPY_TILT']=float(c.np.max(c.np.abs(preds['COPY_TILT']-f['COPY_TILT'])))
c.save('REFERENCE_REPLAY.json',replay);assert max(replay.values())<1e-10
c.save('CREDIT.json',c.old.credit(data,models['TRUE']))
result=c.old.results(data,preds,summary,programs)
result['program_counts']={k:len(v) for k,v in programs.items()};result['all_TRAIN_past_pairs']=len(pairs);result['reference_replay_errors']=replay
result['fit_gap_bounds_nat']={k:m['gap_bound_nat'] for k,m in models.items()}
result['TRAIN']=c.load(c.B91/'TRAIN_SUMMARY.json')
result['cost']={'internal_seconds':c.time.perf_counter()-start,'parent_scalar_queries':parent.scalar_queries,'parent_terminal_queries':parent.terminal_queries,'native_batch_generations':adapter.batch_generations,'program_feature_calls':adapter.calls,'native_build_seconds':adapter.engine.build_seconds,'engine_memory':adapter.engine.memory(),'artifact_bytes':{q.name:q.stat().st_size for q in c.H.iterdir() if q.is_file()},'prior_B91_watch_seconds':96.8146817,'prior_B92_watch_seconds':41.843324999994365}
result['scope']='Compiler-linked fixed B91 model on exposed development EVAL; actual target path queried, no fit/new program/independent final test/GLIM ownership/whole-LM cost/Transformer claim.'
c.save('RESULT.json',result);c.verify()
print('RESULT',result['status'],'GAIN',{k:v['gain_vs_REF_bits'] for k,v in result['scores'].items()},'GATES',result['gates'],flush=True)
