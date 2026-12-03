import core as k
import numpy as np,math
k.verify();model=k.read(k.H/'MODEL.json');result=k.read(k.H/'RESULT.json');freeze=k.read(k.H/'TRAIN_FREEZE.json')
for n,d in freeze['files'].items():assert k.sha(k.H/n)==d
data=dict(np.load(k.B83/'CONTEXT.npz'));parents=k.old.parents();books=k.old.books();reference=k.read(k.B83/'MODEL.json');modal=reference['modal_source_glyph'];refw=np.asarray(reference['models']['STATIC']['weights']);assert np.array_equal(refw,model['reference_STATIC_weights']);static=k.static_class(books['TRUE'],modal);reg=k.read(k.old.B71/'REGISTRY.json');worst=0.;checks=0;maxgap=0.
def independent_categories(s,codec):
    true=books['TRUE'];inv=np.argsort(true);mapped=inv[np.searchsorted(true[inv],books[codec])] if codec=='SHUFFLE' else np.arange(11172);g=mapped;src=int(mapped[s]);return ((g//588==src//588).astype(int)+2*(g//28%21==src//28%21)+4*(g%28==src%28)).astype(int)
for split in ('TRAIN','EVAL'):
    with np.load(k.old.B71/(split+'_ROWS.npz')) as z:raw={n:z[n] for n in z.files}
    mass=dict(np.load(k.H/(split+'_MASS.npz')));route=dict(np.load(k.B83/(split+'_ROUTE.npz')));oldmass=dict(np.load(k.B83/(split+'_MASS.npz')));rows=raw['rows'].astype(int);source=raw['source'];y=raw['y'];active=raw['active'];phi_static=k.old.features('STATIC');staticlabel=k.old.pattern(np.full(len(y),modal),y,books['TRUE'],k.old.MASKS);refgain=np.zeros(len(y));refgain[active]=phi_static[staticlabel[active]]@refw-np.log(oldmass['STATIC'][active]@np.exp(phi_static@refw));rp=route['p']*np.exp(refgain)
    if split=='EVAL':
        with np.load(k.B83/'PREDICTIONS.npz') as z:assert np.max(np.abs(np.log(rp/z['STATIC'])))<3e-12
        with np.load(k.H/'PREDICTIONS.npz') as z:assert np.array_equal(z['STATIC_REFERENCE'],k.reference_point(route,source,y,active,modal,books['TRUE'],refw,oldmass['STATIC']))
    positions=np.flatnonzero(active);chosen=positions[np.linspace(0,len(positions)-1,16,dtype=int)]
    for at in chosen:
        rr=np.full(11172,rows[at],dtype=int);target=np.arange(11172,dtype=np.uint64)+0xac00
        if split=='TRAIN':own=next(i for i in (0,1) if int(raw['doc'][at]) in reg['parent_docs'][i]);bp=k.old.b.predict(data,rr,target,parents[1-own])
        else:bp=(k.old.b.predict(data,rr,target,parents[0])+k.old.b.predict(data,rr,target,parents[1]))/2
        cp=route['beta'][at]*bp
        for t,w in zip(route['target'][at],route['mass'][at]):
            if t>=0:cp[int(t)-0xac00]+=w
        cf=np.exp(phi_static@refw);Z=float((cp*cf[static]).sum()+1-cp.sum());cal=cp*cf[static]/Z;nonhan=(1-cp.sum())/Z
        for family in k.FAMILIES:
            codec=family if family in books else 'TRUE';s=modal if family=='STATIC_RETILT' else int(source[at]);category=independent_categories(s,codec);expected=np.r_[np.bincount(category,weights=cal,minlength=8),nonhan];err=float(np.max(np.abs(expected-mass[family][at])));worst=max(worst,err);assert err<3e-12,(split,int(at),family,err)
            factor=np.exp(k.feature(family)@np.asarray(model['models'][family]['weights']));Zr=float(expected@factor);assert abs((cal*factor[category]/Zr).sum()+nonhan/Zr-1)<3e-12;checks+=1
    for family in k.FAMILIES:
        codec=family if family in books else 'TRUE';s=np.full(len(y),modal) if family=='STATIC_RETILT' else source;label=k.old.pattern(s,y,books[codec],k.old.masks(codec));phi=k.feature(family);w=np.asarray(model['models'][family]['weights']);pm=mass[family][active]*np.exp(phi@w)[None,:];pm/=pm.sum(axis=1)[:,None]
        if split=='TRAIN':
            grad=phi[label[active]].sum(axis=0)-(pm@phi).sum(axis=0)-k.old.LAMBDA*w;gap=float(grad@grad/(2*k.old.LAMBDA));assert gap<=1e-8;maxgap=max(maxgap,gap)
        else:
            gain=np.zeros(len(y));gain[active]=phi[label[active]]@w-np.log(mass[family][active]@np.exp(phi@w));p=rp*np.exp(gain)
            with np.load(k.H/'PREDICTIONS.npz') as z:assert np.max(np.abs(np.log(p/z[family])))<3e-12
            records=k.read(k.old.B77/'EVAL_RECORDS.json');cdoc=np.asarray([r['doc'] for r in records]);cg=np.bincount(route['chunk'],weights=gain/math.log(2),minlength=len(records));score=result['scores'][family];assert abs(cg.sum()-score['gain_bits_vs_STATIC'])<1e-8
            pd=np.array([cg[cdoc==d].sum() for d in reg['EVAL_docs']]);assert np.max(np.abs(pd-score['per_doc_gain_bits']))<1e-8;assert abs(-np.log2(p).mean()-score['BPC'])<1e-12
            known={r['w'] for r in k.read(k.old.B77/'TRAIN_RECORDS.json')};new=np.array([bool(r['w']) and all('가'<=c<='힣' for c in r['w']) and r['w'] not in known for r in records]);nc=np.array([not any(r['hit']) for r in records]);assert abs(cg[new].sum()-score['new_word_gain_bits_vs_STATIC'])<1e-8;assert abs(cg[nc].sum()-score['noncopy_gain_bits_vs_STATIC'])<1e-8
g=np.array([result['scores'][f]['per_doc_gain_bits'] for f in k.FAMILIES]);rng=np.random.default_rng(8403);ix=rng.integers(0,25,(2000,25));boot=g[:,ix].sum(axis=2);controls=[k.FAMILIES.index(f) for f in ('SHUFFLE','STATIC_RETILT','SINGLE','TOKEN','HAN')];assert np.allclose(np.quantile(boot[0],[.025,.975]),result['STATIC_doc_CI_bits'],rtol=0,atol=1e-8);assert np.allclose(np.quantile(boot[0]-boot[controls].max(axis=0),[.025,.975]),result['strongest_control_doc_CI_bits'],rtol=0,atol=1e-8)
with np.load(k.H/'PREDICTIONS.npz') as z:assert np.array_equal(z['TRUE'],z['JAMO'])
k.write('AUDIT.json',dict(status='PASS',full_legal_output_checks=checks,max_dense_vs_compiled_calibrated_mass_error=worst,max_independent_TRAIN_gap_nats=maxgap,frozen_STATIC_reference_preserved=True,all_predictions_scores_subsets_CIs=True,TRUE_JAMO_bitexact=True));print('AUDIT PASS')
