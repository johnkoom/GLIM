import core as c
import pickle,time,gc
import numpy as np

c.verify();start=time.perf_counter();reg=c.load(c.B71/'REGISTRY.json');fold={d:i for i,m in enumerate(reg['parent_docs']) for d in m};D=c.p.boundary_distribution();model,lookup=c.b.models()
with (c.B89/'PARENTS.pkl').open('rb') as f:raw=pickle.load(f)
parent=c.b.AggregateParent(raw,sorted(D));records=c.load(c.B77/'TRAIN_RECORDS.json');known=set(c.load(c.B77/'TRAIN_WORDS.json'));programs,discovery=c.discover(records)
c.save('PROGRAMS.json',programs);c.save('DISCOVERY.json',discovery);wordlist,radix,pairs=c.training_pairs(records,known);ids={w:j+1 for j,w in enumerate(wordlist)}
c.save('PAIR_WORDS.json',wordlist);np.savez_compressed(c.H/'PAIR_CODES.npz',codes=np.asarray(sorted(pairs),dtype=np.uint64),radix=np.asarray(radix))
print('DISCOVERY', {k:len(v) for k,v in programs.items()}, 'PAST PAIRS',len(pairs),flush=True)
train,ts=c.cache('TRAIN',programs,parent,model,lookup,D,known,fold,ids,radix,pairs,discovery);np.savez_compressed(c.H/'TRAIN_CACHE.npz',**train);c.save('TRAIN_SUMMARY.json',ts);models=c.fit(train,programs);c.save('MODEL.json',models);np.savez_compressed(c.H/'TRAIN_PREDICTIONS.npz',**c.scores(train,models))
c.save('TRAIN_FREEZE.json',{'files':{n:c.sha(c.H/n) for n in ('PROGRAMS.json','DISCOVERY.json','PAIR_WORDS.json','PAIR_CODES.npz','TRAIN_CACHE.npz','TRAIN_SUMMARY.json','MODEL.json','TRAIN_PREDICTIONS.npz','FIT_TRUE.json','FIT_TOKEN_PROGRAM.json','FIT_SWAPPED_VALUE.json')},'EVAL_content_parsed':False,'complete_OOF_program_selection':False,'input_pair_scope':'all eligible TRAIN past ordered pairs, not selected positives'})
del train;gc.collect();print('TRAIN FROZEN',ts['internal_seconds'],{n:m['gap_bound_nat'] for n,m in models.items()},flush=True)
ev,es=c.cache('EVAL',programs,parent,model,lookup,D,known,fold,ids,radix,pairs,discovery);np.savez_compressed(c.H/'EVAL_CACHE.npz',**ev);preds=c.scores(ev,models);replay={}
with np.load(c.B77/'PREDICTIONS.npz') as old:replay['REF']=float(np.max(np.abs(preds['REF']-old['COUNT_ROUTE'])))
with np.load(c.B90/'PREDICTIONS.npz') as old:replay['COPY_TILT']=float(np.max(np.abs(preds['COPY_TILT']-old['COPY_TILT'])))
c.save('REFERENCE_REPLAY.json',replay);assert max(replay.values())<1e-10
np.savez_compressed(c.H/'PREDICTIONS.npz',**preds);c.save('CREDIT.json',c.credit(ev,models['TRUE']))
result=c.results(ev,preds,es,programs);result['TRAIN']=ts;result['program_counts']={k:len(v) for k,v in programs.items()};result['all_TRAIN_past_pairs']=len(pairs);result['reference_replay_errors']=replay;result['fit_gap_bounds_nat']={k:m['gap_bound_nat'] for k,m in models.items()}
result['cost']={'internal_seconds':time.perf_counter()-start,'parent_scalar_queries':parent.scalar_queries,'terminal_aggregate_queries':parent.terminal_queries,'parent_layer_lookups':parent.layer_lookups,'terminal_index_addresses':sum(len(t) for par in parent.terminal_index for t in par.values()),'terminal_index_seconds':parent.index_seconds,'coefficient_values':{k:len(m['theta']) for k,m in models.items()},'artifact_bytes':{p.name:p.stat().st_size for p in c.H.iterdir() if p.is_file()}}
c.save('RESULT.json',result);print('RESULT',result['status'],{k:v['gain_vs_REF_bits'] for k,v in result['scores'].items()},'GENERATED',es['layer_counts']['generated'],flush=True)
