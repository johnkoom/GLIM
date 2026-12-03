import core as k
import numpy as np, time, math
start=time.perf_counter();k.verify();assert k.read(k.H/'SMOKE.json')['status']=='PASS'
data,words=k.dataset();parents=k.parents();books=k.books();reg=k.read(k.B71/'REGISTRY.json');sub=reg['parent_docs']
np.savez_compressed(k.H/'CONTEXT.npz',**data)
compiled={family:[k.compile_tables(p,book,k.masks(family)) for p in parents] for family,book in books.items()}
with np.load(k.B71/'TRAIN_ROWS.npz') as z:tr={key:z[key] for key in z.files}
with np.load(k.B71/'TRAIN_CACHE.npz') as z:basep=z['p']
rows=tr['rows'].astype(int);active=tr['active'];source=tr['source'];y=tr['y'];records=k.read(k.B77/'TRAIN_RECORDS.json');route=k.make_route(records,tr['doc'],y,basep)
with np.load(k.B77/'TRAIN_L.npz') as z:originalL=z['L']
model77=next(m for m in k.read(k.B77/'MODEL.json') if m['kind']=='COUNT_ROUTE');lookup={tuple(key):np.asarray(w) for key,w in zip(model77['keys'],model77['weights'])};W=np.asarray([lookup.get(tuple(r['countkey']),np.asarray(model77['global'])) for r in records]);score=originalL+np.log(W);mx=score.max(axis=1);originalll=mx+np.log(np.exp(score-mx[:,None]).sum(axis=1));replay=np.bincount(route['chunk'],weights=np.log(route['p']),minlength=len(records));assert np.max(np.abs(replay-originalll))<1e-10
modal=[]
for stride,n in [(588,19),(28,21),(1,28)]:modal.append(int(np.bincount(source[active]//stride%n,minlength=n).argmax()))
modalglyph=modal[0]*588+modal[1]*28+modal[2];models={};trainmass={};training={};roundoff={}
for family in k.FAMILIES:
    codec=family if family in books else 'TRUE'; s=np.full(len(rows),modalglyph,dtype=int) if family=='STATIC' else source
    groups,worst=k.prepare_groups(data,rows,s,parents,compiled[codec],sub,True);mass=k.route_groups(groups,route,s,books[codec],k.masks(codec));label=k.pattern(s,y,books[codec],k.masks(codec));phi=k.features(family)
    models[family]=k.fit(mass[active],label[active],phi);trainmass[family]=mass;gain=np.zeros(len(y));gain[active]=k.loggain(models[family],mass[active],label[active],phi);training[family]=dict(gain_bits=float(gain.sum()/math.log(2)),active_symbols=int(active.sum()));roundoff[family]=worst
    k.write('TRAIN_PROGRESS.json',dict(completed=list(models),accepted_updates=sum(m['updates'] for m in models.values())));assert sum(m['updates'] for m in models.values())<=420
assert np.array_equal(trainmass['TRUE'],trainmass['JAMO']) and models['TRUE']['weights']==models['JAMO']['weights']
k.write('MODEL.json',dict(models=models,modal_source_fields=modal,modal_source_glyph=modalglyph,TRAIN_scores=training,roundoff_min=roundoff))
np.savez_compressed(k.H/'TRAIN_MASS.npz',**trainmass);np.savez_compressed(k.H/'TRAIN_ROUTE.npz',**route)
frozen={name:k.sha(k.H/name) for name in ('MODEL.json','TRAIN_MASS.npz','TRAIN_ROUTE.npz','CONTEXT.npz')};k.write('TRAIN_FREEZE.json',dict(files=frozen,TRAIN_symbols=len(y),TRAIN_active=int(active.sum()),shared_exposed_corpus_parsed_before_fit=True,EVAL_metrics_used_for_training=False,seconds=time.perf_counter()-start))
# First EVAL scoring or evaluation-route construction.
with np.load(k.B71/'EVAL_ROWS.npz') as z:ev={key:z[key] for key in z.files}
with np.load(k.B71/'EVAL_PROBABILITIES.npz') as z:basep=z['parent']
rows=ev['rows'].astype(int);active=ev['active'];source=ev['source'];y=ev['y'];records=k.read(k.B77/'EVAL_RECORDS.json');route=k.make_route(records,ev['doc'],y,basep)
with np.load(k.B77/'PREDICTIONS.npz') as z:originalll=z['COUNT_ROUTE']
replay=np.bincount(route['chunk'],weights=np.log(route['p']),minlength=len(records));assert np.max(np.abs(replay-originalll))<1e-10
known={r['w'] for r in k.read(k.B77/'TRAIN_RECORDS.json')};new=np.asarray([bool(r['w']) and all('가'<=c<='힣' for c in r['w']) and r['w'] not in known for r in records]);noncopy=np.asarray([not any(r['hit']) for r in records]);newwords={r['w'] for r,v in zip(records,new) if v};newdocs={r['doc'] for r,v in zip(records,new) if v};cdoc=np.asarray([r['doc'] for r in records]);docs=reg['EVAL_docs'];pred={'COUNT':route['p']};massdict={};scores={};docg=[]
for family in k.FAMILIES:
    codec=family if family in books else 'TRUE';s=np.full(len(rows),modalglyph,dtype=int) if family=='STATIC' else source
    groups,worst=k.prepare_groups(data,rows,s,parents,compiled[codec],sub,False);mass=k.route_groups(groups,route,s,books[codec],k.masks(codec));label=k.pattern(s,y,books[codec],k.masks(codec));gain=np.zeros(len(y));gain[active]=k.loggain(models[family],mass[active],label[active],k.features(family));pred[family]=route['p']*np.exp(gain);assert np.all(pred[family]>0) and np.all(pred[family]<=1+2e-12)
    cg=np.bincount(route['chunk'],weights=gain/math.log(2),minlength=len(records));perdoc=[float(cg[cdoc==d].sum()) for d in docs];docg.append(perdoc);massdict[family]=mass
    scores[family]=dict(gain_bits=float(cg.sum()),BPC=float(-np.log2(pred[family]).sum()/len(y)),noncopy_gain_bits=float(cg[noncopy].sum()),new_word_gain_bits=float(cg[new].sum()),per_doc_gain_bits=perdoc,changed_symbols=int(np.sum(np.abs(gain)>1e-12)),TRAIN_gain_bits=training[family]['gain_bits'])
assert np.array_equal(pred['TRUE'],pred['JAMO'])
g=np.asarray(docg);rng=np.random.default_rng(8303);indices=rng.integers(0,len(docs),(2000,len(docs)));draw=g[:,indices].sum(axis=2);controls=[k.FAMILIES.index(x) for x in ('SHUFFLE','STATIC','SINGLE','TOKEN','HAN')];ci_count=np.quantile(draw[0],[.025,.975]).tolist();ci_control=np.quantile(draw[0]-draw[controls].max(axis=0),[.025,.975]).tolist()
sample=len(newwords)>=20 and len(newdocs)>=8;gates=dict(positive_COUNT=scores['TRUE']['gain_bits']>0,positive_noncopy=scores['TRUE']['noncopy_gain_bits']>0,positive_new_word=scores['TRUE']['new_word_gain_bits']>0,new_word_sample=sample,COUNT_doc_CI=ci_count[0]>0,strongest_control_doc_CI=ci_control[0]>0)
status='LIMITED_SIGNAL_IN_FULLFIELD_OUTPUT_SCOPE' if all(gates.values()) else 'INCONCLUSIVE_TRANSFER_SAMPLE' if all(v for name,v in gates.items() if name!='new_word_sample') else 'NO_GAIN_IN_FULLFIELD_OUTPUT_SCOPE'
np.savez_compressed(k.H/'EVAL_MASS.npz',**massdict);np.savez_compressed(k.H/'EVAL_ROUTE.npz',**route);np.savez_compressed(k.H/'PREDICTIONS.npz',**pred)
for name,digest in frozen.items():assert k.sha(k.H/name)==digest
result=dict(status=status,gates=gates,scores=scores,COUNT_BPC=float(-np.log2(route['p']).mean()),COUNT_loss_bits=float(-np.log2(route['p']).sum()),COUNT_doc_CI_bits=ci_count,strongest_control_doc_CI_bits=ci_control,TRAIN_symbols=len(tr['y']),EVAL_symbols=len(y),EVAL_active=int(active.sum()),EVAL_EOS=int((y==k.EOS).sum()),new_word_count=len(newwords),new_word_docs=len(newdocs),new_word_chunks=int(new.sum()),noncopy_chunks=int(noncopy.sum()),accepted_updates=sum(m['updates'] for m in models.values()),runtime_seconds=time.perf_counter()-start,stage2_checklist_percent=83,goal_percent=0,independent_agent_review=False,scope='exposed development full-field tilt on fixed COUNT; no independent confirmation, total-cost or Transformer claim')
k.write('RESULT.json',result);print(k.json.dumps(result,ensure_ascii=False))
