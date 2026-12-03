import core as k
import numpy as np,time,math,gc,json
start=time.perf_counter();k.verify();assert k.read(k.H/'SMOKE.json')['status']=='PASS';data=dict(np.load(k.B83/'CONTEXT.npz'));parents=k.old.parents();books=k.old.books();reg=k.read(k.old.B71/'REGISTRY.json');reference=k.read(k.B83/'MODEL.json');modal=reference['modal_source_glyph'];refw=np.asarray(reference['models']['STATIC']['weights']);static=k.static_class(books['TRUE'],modal)
compiled={codec:[k.compile_joint(p,book,k.old.masks(codec),static) for p in parents] for codec,book in books.items()}
with np.load(k.old.B71/'TRAIN_ROWS.npz') as z:tr={n:z[n] for n in z.files}
route=dict(np.load(k.B83/'TRAIN_ROUTE.npz'));oldmass=dict(np.load(k.B83/'TRAIN_MASS.npz'));rows=tr['rows'].astype(int);source=tr['source'];active=tr['active'];y=tr['y'];masscache={};models={};training={};marginal_errors={};norm_error={};jointmin={}
reference_p=k.reference_point(route,source,y,active,modal,books['TRUE'],refw,oldmass['STATIC'])
for codec,book in books.items():
    joint,other,worst=k.joint_groups(data,rows,source,parents,compiled[codec],reg['parent_docs'],True,route,book,k.old.masks(codec),static);cal,norm,sm,dm=k.calibrate(joint,other,refw)
    err=max(float(np.max(np.abs(sm-oldmass['STATIC']))),float(np.max(np.abs(dm-oldmass[codec]))));assert err<3e-12,(codec,err);marginal_errors[codec]=err;jointmin[codec]=worst;masscache[codec]=cal
    expected=oldmass['STATIC']@np.exp(k.old.features('STATIC')@refw);ne=float(np.max(np.abs(norm-expected)));assert ne<3e-12;norm_error[codec]=ne
    del joint;gc.collect()
for family in k.FAMILIES:
    if family=='STATIC_RETILT':mass,_=k.static_calibrated(oldmass['STATIC'],refw);s=np.full(len(y),modal,dtype=int);codec='TRUE'
    else:codec=family if family in books else 'TRUE';mass=masscache[codec];s=source
    label=k.old.pattern(s,y,books[codec],k.old.masks(codec));phi=k.feature(family);models[family]=k.old.fit(mass[active],label[active],phi);gain=np.zeros(len(y));gain[active]=k.old.loggain(models[family],mass[active],label[active],phi);training[family]=dict(gain_bits_vs_STATIC=float(gain.sum()/math.log(2)),active=int(active.sum()));masscache[family]=mass
    k.write('TRAIN_PROGRESS.json',dict(completed=list(models),updates=sum(m['updates'] for m in models.values())));assert sum(m['updates'] for m in models.values())<=420
assert np.array_equal(masscache['TRUE'],masscache['JAMO']) and models['TRUE']['weights']==models['JAMO']['weights']
k.write('MODEL.json',dict(models=models,reference_STATIC_weights=refw.tolist(),modal_source=modal,TRAIN_scores=training,TRAIN_marginal_errors=marginal_errors,TRAIN_reference_normalizer_errors=norm_error,TRAIN_joint_roundoff_min=jointmin));np.savez_compressed(k.H/'TRAIN_MASS.npz',**{f:masscache[f] for f in k.FAMILIES});np.savez_compressed(k.H/'TRAIN_REFERENCE.npz',p=reference_p)
frozen={n:k.sha(k.H/n) for n in ('MODEL.json','TRAIN_MASS.npz','TRAIN_REFERENCE.npz')};k.write('TRAIN_FREEZE.json',dict(files=frozen,seconds=time.perf_counter()-start,reference_unchanged=True,EVAL_metrics_used_for_fit=False))
# EVAL inputs and new scoring start after the residual weights are frozen.
with np.load(k.old.B71/'EVAL_ROWS.npz') as z:ev={n:z[n] for n in z.files}
route=dict(np.load(k.B83/'EVAL_ROUTE.npz'));oldmass=dict(np.load(k.B83/'EVAL_MASS.npz'));rows=ev['rows'].astype(int);source=ev['source'];active=ev['active'];y=ev['y'];masscache={};ev_errors={}
reference_p=k.reference_point(route,source,y,active,modal,books['TRUE'],refw,oldmass['STATIC'])
with np.load(k.B83/'PREDICTIONS.npz') as z:assert np.array_equal(reference_p,z['STATIC'])
for codec,book in books.items():
    joint,other,worst=k.joint_groups(data,rows,source,parents,compiled[codec],reg['parent_docs'],False,route,book,k.old.masks(codec),static);cal,norm,sm,dm=k.calibrate(joint,other,refw);err=max(float(np.max(np.abs(sm-oldmass['STATIC']))),float(np.max(np.abs(dm-oldmass[codec]))));assert err<3e-12;masscache[codec]=cal;ev_errors[codec]=err;del joint;gc.collect()
records=k.read(k.old.B77/'EVAL_RECORDS.json');known={r['w'] for r in k.read(k.old.B77/'TRAIN_RECORDS.json')};new=np.asarray([bool(r['w']) and all('가'<=c<='힣' for c in r['w']) and r['w'] not in known for r in records]);noncopy=np.asarray([not any(r['hit']) for r in records]);cdoc=np.asarray([r['doc'] for r in records]);docs=reg['EVAL_docs'];scores={};pred=dict(STATIC_REFERENCE=reference_p,COUNT=route['p']);npred={}
for family in k.FAMILIES:
    if family=='STATIC_RETILT':mass,_=k.static_calibrated(oldmass['STATIC'],refw);s=np.full(len(y),modal,dtype=int);codec='TRUE'
    else:codec=family if family in books else 'TRUE';mass=masscache[codec];s=source
    label=k.old.pattern(s,y,books[codec],k.old.masks(codec));phi=k.feature(family);gain=np.zeros(len(y));gain[active]=k.old.loggain(models[family],mass[active],label[active],phi);p=reference_p*np.exp(gain);assert np.all(p>0) and np.all(p<=1+3e-12);pred[family]=p;npred[family]=mass
    cg=np.bincount(route['chunk'],weights=gain/math.log(2),minlength=len(records));perdoc=[float(cg[cdoc==d].sum()) for d in docs];scores[family]=dict(gain_bits_vs_STATIC=float(cg.sum()),gain_bits_vs_COUNT=float(np.log2(p/route['p']).sum()),BPC=float(-np.log2(p).mean()),noncopy_gain_bits_vs_STATIC=float(cg[noncopy].sum()),new_word_gain_bits_vs_STATIC=float(cg[new].sum()),per_doc_gain_bits=perdoc,changed_symbols=int(np.sum(np.abs(gain)>1e-12)),TRAIN_gain_bits_vs_STATIC=training[family]['gain_bits_vs_STATIC'])
assert np.array_equal(pred['TRUE'],pred['JAMO'])
g=np.asarray([scores[f]['per_doc_gain_bits'] for f in k.FAMILIES]);rng=np.random.default_rng(8403);indices=rng.integers(0,25,(2000,25));boot=g[:,indices].sum(axis=2);ctrl=[k.FAMILIES.index(f) for f in ('SHUFFLE','STATIC_RETILT','SINGLE','TOKEN','HAN')];ci_ref=np.quantile(boot[0],[.025,.975]).tolist();ci_control=np.quantile(boot[0]-boot[ctrl].max(axis=0),[.025,.975]).tolist();newwords={r['w'] for r,v in zip(records,new) if v};newdocs={r['doc'] for r,v in zip(records,new) if v};sample=len(newwords)>=20 and len(newdocs)>=8
gates=dict(positive_STATIC=scores['TRUE']['gain_bits_vs_STATIC']>0,positive_noncopy=scores['TRUE']['noncopy_gain_bits_vs_STATIC']>0,positive_new_word=scores['TRUE']['new_word_gain_bits_vs_STATIC']>0,new_word_sample=sample,STATIC_doc_CI=ci_ref[0]>0,strongest_control_doc_CI=ci_control[0]>0);status='LIMITED_SIGNAL_IN_CALIBRATED_RELATION_SCOPE' if all(gates.values()) else 'INCONCLUSIVE_TRANSFER_SAMPLE' if all(v for n,v in gates.items() if n!='new_word_sample') else 'NO_GAIN_IN_CALIBRATED_RELATION_SCOPE'
np.savez_compressed(k.H/'EVAL_MASS.npz',**npred);np.savez_compressed(k.H/'PREDICTIONS.npz',**pred)
for n,h in frozen.items():assert k.sha(k.H/n)==h
result=dict(status=status,gates=gates,scores=scores,STATIC_REFERENCE_BPC=float(-np.log2(reference_p).mean()),STATIC_doc_CI_bits=ci_ref,strongest_control_doc_CI_bits=ci_control,EVAL_joint_marginal_errors=ev_errors,TRAIN_symbols=len(tr['y']),EVAL_symbols=len(y),EVAL_active=int(active.sum()),new_word_count=len(newwords),new_word_docs=len(newdocs),accepted_updates=sum(m['updates'] for m in models.values()),runtime_seconds=time.perf_counter()-start,reference_unchanged=True,stage2_checklist_percent=83,goal_percent=0,scope='exposed development residual source relation after fixed calibration; not independent confirmation or total-cost/Transformer win');k.write('RESULT.json',result);print(json.dumps(result,ensure_ascii=False))
