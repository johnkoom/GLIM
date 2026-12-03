import core as k
import numpy as np,math,json
k.verify(); result=k.read(k.H/'RESULT.json'); frozen=k.read(k.H/'TRAIN_FREEZE.json')
for name,digest in frozen['files'].items():assert k.sha(k.H/name)==digest
data=dict(np.load(k.H/'CONTEXT.npz'));parents=k.parents();books=k.books();reg=k.read(k.B71/'REGISTRY.json');model=k.read(k.H/'MODEL.json');worst=0.;full_output_checks=0
def cats(source,book):
    # Independent categorical decomposition; not the compiler's XOR predicates.
    true=books['TRUE'];inv=np.argsort(true);represented=inv[np.searchsorted(true[inv],book)];s=int(represented[source]);g=represented
    return ((g//588==s//588).astype(int)+2*(g//28%21==s//28%21)+4*(g%28==s%28)).astype(int)
for split in ('TRAIN','EVAL'):
    with np.load(k.B71/(split+'_ROWS.npz')) as z:rows={name:z[name] for name in z.files}
    route=dict(np.load(k.H/(split+'_ROUTE.npz')));masses=dict(np.load(k.H/(split+'_MASS.npz')));indices=rows['rows'].astype(int);active=rows['active'];y=rows['y'];source=rows['source'];assert np.array_equal(y,data['y'][indices]) and np.array_equal(rows['doc'],data['doc'][indices])
    if split=='TRAIN':
        base=np.empty(len(y))
        for i in (0,1):
            take=np.isin(rows['doc'],reg['parent_docs'][i]);base[take]=k.b.predict(data,indices[take],y[take],parents[1-i])
        with np.load(k.B71/'TRAIN_CACHE.npz') as z:assert np.array_equal(base,z['p'])
    else:
        base=(k.b.predict(data,indices,y,parents[0])+k.b.predict(data,indices,y,parents[1]))/2
        with np.load(k.B71/'EVAL_PROBABILITIES.npz') as z:assert np.array_equal(base,z['parent'])
    records=k.read(k.B77/(split+'_RECORDS.json'));reconstructed=np.bincount(route['chunk'],weights=np.log(route['p']),minlength=len(records))
    if split=='EVAL':
        with np.load(k.B77/'PREDICTIONS.npz') as z:assert np.max(np.abs(reconstructed-z['COUNT_ROUTE']))<1e-10
    positions=np.flatnonzero(active);selected=positions[np.linspace(0,len(positions)-1,16,dtype=int)]
    for at in selected:
        rr=np.full(11172,indices[at],dtype=int);targets=np.arange(11172,dtype=np.uint64)+0xac00
        if split=='TRAIN':
            own=next(i for i in (0,1) if int(rows['doc'][at]) in reg['parent_docs'][i]);bp=k.b.predict(data,rr,targets,parents[1-own])
        else:bp=(k.b.predict(data,rr,targets,parents[0])+k.b.predict(data,rr,targets,parents[1]))/2
        p=route['beta'][at]*bp
        for t,m in zip(route['target'][at],route['mass'][at]):
            if t>=0:p[int(t)-0xac00]+=m
        assert np.all(p>0) and p.sum()<=1+2e-12
        for family in k.FAMILIES:
            codec=family if family in books else 'TRUE';s=model['modal_source_glyph'] if family=='STATIC' else int(source[at])
            category=(cats(s,books[codec]) if codec!='JAMO' else cats(s,books['TRUE']));group=np.r_[np.bincount(category,weights=p,minlength=8),1-p.sum()]
            error=float(np.max(np.abs(group-masses[family][at])));worst=max(worst,error);assert error<2e-12,(split,int(at),family,error)
            phi=k.features(family);w=np.asarray(model['models'][family]['weights']);f=np.exp(phi@w);Z=float(group@f);normalized=p*f[category]/Z;other=group[8]/Z;assert abs(normalized.sum()+other-1)<2e-12
            full_output_checks+=1
    for family in k.FAMILIES:
        phi=k.features(family);w=np.asarray(model['models'][family]['weights']);m=masses[family][active];prob=m*np.exp(phi@w);prob/=prob.sum(axis=1)[:,None]
        s=np.full(len(y),model['modal_source_glyph'],dtype=int) if family=='STATIC' else source;codec=family if family in books else 'TRUE';labels=k.pattern(s,y,books[codec],k.masks(codec))
        if split=='TRAIN':
            grad=phi[labels[active]].sum(axis=0)-(prob@phi).sum(axis=0)-k.LAMBDA*w;gap=float(grad@grad/(2*k.LAMBDA));assert gap<=1e-8
            assert abs(gap-model['models'][family]['gap_nats'])<1e-10
        else:
            gain=np.zeros(len(y));gain[active]=phi[labels[active]]@w-np.log(m@np.exp(phi@w));pred=route['p']*np.exp(gain)
            with np.load(k.H/'PREDICTIONS.npz') as z:assert np.max(np.abs(np.log(pred/z[family])))<2e-12
            cg=np.bincount(route['chunk'],weights=gain/math.log(2),minlength=len(records));cdoc=np.asarray([r['doc'] for r in records]);score=result['scores'][family];assert abs(cg.sum()-score['gain_bits'])<1e-8
            assert abs(-np.log2(pred).mean()-score['BPC'])<1e-12
            perdoc=np.asarray([cg[cdoc==d].sum() for d in reg['EVAL_docs']]);assert np.max(np.abs(perdoc-score['per_doc_gain_bits']))<1e-8
            nc=np.asarray([not any(r['hit']) for r in records]);assert abs(cg[nc].sum()-score['noncopy_gain_bits'])<1e-8
            known={r['w'] for r in k.read(k.B77/'TRAIN_RECORDS.json')};new=np.asarray([bool(r['w']) and all('가'<=c<='힣' for c in r['w']) and r['w'] not in known for r in records]);assert abs(cg[new].sum()-score['new_word_gain_bits'])<1e-8
draws=np.asarray([result['scores'][f]['per_doc_gain_bits'] for f in k.FAMILIES]);rng=np.random.default_rng(8303);idx=rng.integers(0,25,(2000,25));boot=draws[:,idx].sum(axis=2);control=[k.FAMILIES.index(f) for f in ('SHUFFLE','STATIC','SINGLE','TOKEN','HAN')]
assert np.allclose(np.quantile(boot[0],[.025,.975]),result['COUNT_doc_CI_bits'],rtol=0,atol=1e-8)
assert np.allclose(np.quantile(boot[0]-boot[control].max(axis=0),[.025,.975]),result['strongest_control_doc_CI_bits'],rtol=0,atol=1e-8)
with np.load(k.H/'PREDICTIONS.npz') as z:assert np.array_equal(z['TRUE'],z['JAMO'])
k.write('AUDIT.json',dict(status='PASS',full_Han_output_normalization_checks=full_output_checks,max_compiled_mass_vs_dense_error=worst,TRAIN_gradient_certified=True,all_BASE_point_probabilities_bitexact=True,all_COUNT_EVAL_chunk_likelihoods=True,all_model_scores_and_CIs=True,TRUE_JAMO_bitexact=True,independent_agent_review=False));print('AUDIT PASS',worst)
