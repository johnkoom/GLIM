"""Independent whole-EVAL strings/Jamo, saved distribution and raw symbol audit."""
import core as c
from collections import defaultdict

c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256'],e['path']
programs,models,discovery,ids,radix,pairs,known=c.parts()
records=c.load(c.B77/'EVAL_RECORDS.json');data=c.old.b.unpack(c.H/'EVAL_CACHE.npz');result=c.load(c.H/'RESULT.json')
with c.np.load(c.H/'PREDICTIONS.npz') as f:preds={n:f[n] for n in f.files}
N=len(records);K=int(data['K']);matrix=c.np.full((N,K),-1,dtype=c.np.int32)
matrix[data['row'][data['entry']],data['feature']]=data['entry']
assert int((matrix>=0).sum())==len(data['entry'])
jobs=c.frozen.jobs();jamo=c.compiler.Engine('JAMO',jobs)
generated=c.np.zeros(N,dtype=bool);newgen=c.np.zeros(N,dtype=bool);newpair=c.np.zeros(N,dtype=bool);newsource=c.np.zeros(N,dtype=bool);noncopy=c.np.zeros(N,dtype=bool)
hit_templates=set();hit_docs=set();actual_unseen_templates=set();actual_unseen_donors=set();novelhits=[];actual_counts=defaultdict(int);by_template=defaultdict(set);formclasses=defaultdict(int)
histories={};active=0;duplicate=0
for i,r in enumerate(records):
    source=r['sources'];prior=histories.setdefault(r['doc'],[])
    assert source==list(reversed(prior[-8:])),(i,'strict causal history')
    expected=[source[j] if j<len(source) else None for j in range(8)]
    expected.extend(c.old.reference_execute(source,prog,swap) for prog,swap in jobs)
    assert expected==jamo.execute(source),(i,'Jamo independent string')
    for f,out in enumerate(expected):
        idx=int(matrix[i,f]);assert (idx<0)==(out is None)
        if out is not None:assert out==data['word'][idx];active+=1
    duplicate+=sum(w is not None for w in expected)-len(set(w for w in expected if w is not None))
    noncopy[i]=r['w'] not in source;newsource[i]=any(w not in known for w in source)
    eligible=[(a,w) for a,w in enumerate(source) if 1<=len(w)<=16 and all('가'<=ch<='힣' for ch in w)]
    def isnew(left,right):return left not in ids or right not in ids or ids[left]*radix+ids[right] not in pairs
    newpair[i]=len(source)>=3 and any(a!=b and isnew(left,right) for a,left in eligible for b,right in eligible)
    classes=set()
    for pi,prog in enumerate(programs['TRUE']):
        out=expected[8+pi]
        if out!=r['w'] or not noncopy[i]:continue
        generated[i]=True;actual_counts[prog[0]]+=1;left,right=source[prog[1]],source[prog[2]]
        by_template[(tuple(prog),left)].add(r['w'])
        classes.add('template_erased' if prog[0]=='FIELD' and len(left)==1 and prog[-1]==7 else 'formal_template_preserved')
        if isnew(left,right):
            newgen[i]=True;hit_templates.add(left);hit_docs.add(r['doc']);novelhits.append({'row':i,'program_index':pi,'template':left,'donor':right,'target':r['w'],'template_TRAIN_unregistered':left not in known,'donor_TRAIN_unregistered':right not in known})
            if left not in known:actual_unseen_templates.add(left)
            if right not in known:actual_unseen_donors.add(right)
    if classes:formclasses['mixed' if len(classes)>1 else next(iter(classes))]+=1
    if r['w'] and all('가'<=ch<='힣' for ch in r['w']):prior.append(r['w'])
assert active==len(data['entry'])
for name,mask in (('generated',generated),('newgenerated',newgen),('newpair',newpair),('newsource',newsource),('noncopy',noncopy)):assert c.np.array_equal(mask,data[name]),name
assert sorted(hit_templates)==result['EVAL']['unseen_generated_template_words']
assert sorted(hit_docs)==result['EVAL']['unseen_generated_docs']

# Reconstruct every raw document including whitespace, non-Hangul and EOS.
with c.np.load(c.B71/'EVAL_ROWS.npz') as f:rowdoc=f['doc'];y=f['y']
cursor=0;symbol_count=0;docpositions=defaultdict(int)
for r in records:
    assert r['pos']==docpositions[r['doc']]
    piece=[*map(ord,r['w']),int(r['d'])];n=len(piece)
    assert c.np.array_equal(y[cursor:cursor+n],piece) and c.np.all(rowdoc[cursor:cursor+n]==r['doc'])
    cursor+=n;symbol_count+=n;docpositions[r['doc']]+=n
assert cursor==len(y)==result['EVAL']['symbols'];assert len(docpositions)==25

# Independent feature incidence scores and normalizer, all rows/all four arms.
copy=c.load(c.B90/'MODEL.json')['COPY_TILT'];arms={'COPY_TILT':copy,**models}
independent={'REF':data['base']};maxlp=maxgradient=maxnorm=0.
for name,model in arms.items():
    lookup={int(f):j for j,f in enumerate(model['columns'])};take=c.np.asarray([int(f) in lookup for f in data['feature']],dtype=bool)
    selected_entry=data['entry'][take];selected_feature=c.np.asarray([lookup[int(f)] for f in data['feature'][take]],dtype=c.np.int32);theta=c.np.asarray(model['theta'])
    score=c.np.bincount(selected_entry,weights=theta[selected_feature],minlength=len(data['row']))
    z=c.np.log(data['rest']).copy();c.np.logaddexp.at(z,data['row'],data['logmass']+score)
    post=c.np.exp(data['logmass']+score-z[data['row']])
    norm=data['rest']*c.np.exp(-z)+c.np.bincount(data['row'],weights=post,minlength=N)
    delta=c.np.bincount(data['row'],weights=score*data['match'],minlength=N)-z
    independent[name]=data['base']+delta
    gradient=c.np.bincount(selected_feature,weights=post[selected_entry]-data['match'][selected_entry],minlength=len(theta))+theta
    implementation=c.old.b.Objective(data,model['columns']).evaluate(theta)
    maxlp=max(maxlp,float(c.np.max(c.np.abs(independent[name]-preds[name]))));maxgradient=max(maxgradient,float(c.np.max(c.np.abs(gradient-implementation[1]))));maxnorm=max(maxnorm,float(c.np.max(c.np.abs(norm-1))))
assert maxlp<1e-10 and maxgradient<1e-8 and maxnorm<1e-12
assert c.np.array_equal(data['match'],data['word']==c.np.asarray([r['w'] for r in records],dtype=str)[data['row']])

# Fresh scalar target path and direct sum over all 30 possible boundaries.
D=c.p.boundary_distribution();weight_model,lookup=c.old.b.models()
with (c.B89/'PARENTS.pkl').open('rb') as f:raw=c.pickle.load(f)
parent=c.old.b.AggregateParent(raw,sorted(D));context,_=c.old.b.contexts('EVAL')
maxtarget=maxmass=0.;boundary_words=0
for i in c.np.linspace(0,N-1,8,dtype=int):
    i=int(i);r=records[i];state=context[(r['doc'],r['pos'])]
    end,lp=parent.prefix(state,r['w'],'CHAR_MIX');actual=lp+c.math.log(parent.scalar(end,int(r['d']),'CHAR_MIX'))
    maxtarget=max(maxtarget,abs(actual-r['lp']))
    none,copies=c.old.b.weight_parts(weight_model,lookup,state);copyhit=copies.get(r['w'],0.)
    ref=float(c.np.logaddexp(c.math.log(none)+actual,c.math.log(copyhit)+c.math.log(D[int(r['d'])]) if copyhit else -c.math.inf))
    maxtarget=max(maxtarget,abs(ref-data['base'][i]))
    entries=c.np.flatnonzero(data['row']==i)
    chosen=sorted(set(c.np.linspace(0,len(entries)-1,min(3,len(entries)),dtype=int))) if len(entries) else []
    for j in chosen:
        entry=int(entries[j]);w=str(data['word'][entry]);direct=c.p.Parent.word(parent,state,w,'CHAR_MIX',sorted(D))
        assert direct['mass']>0
        mass=float(c.np.logaddexp(c.math.log(none)+c.math.log(direct['mass']),c.math.log(copies[w]) if copies.get(w,0)>0 else -c.math.inf))
        maxmass=max(maxmass,abs(mass-data['logmass'][entry]));boundary_words+=1
assert maxtarget<=1e-10 and maxmass<=1e-10

# Independent scalar scores and document bootstrap; no reuse of results().
docs=sorted(set(map(int,data['doc'])));maxscore=0.
for name,lp in independent.items():
    score=result['scores'][name]
    values={'loss_bits':float(-lp.sum()/c.math.log(2)),'BPC':float(-lp.sum()/c.math.log(2)/symbol_count),'gain_vs_REF_bits':float(((lp-independent['REF'])/c.math.log(2)).sum())}
    for layer in ('newsource','newpair','noncopy','generated','newgenerated'):values[layer+'_gain_bits']=float(((lp-independent['REF'])/c.math.log(2))[data[layer]].sum())
    for key,value in values.items():maxscore=max(maxscore,abs(value-score[key]))
assert maxscore<1e-8
ciout={}
for key,mask in (('overall_strongest_doc_CI_bits',c.np.ones(N,dtype=bool)),('newpair_strongest_doc_CI_bits',newpair)):
    gains=c.np.asarray([[float(((independent['TRUE']-independent[name])/c.math.log(2))[mask&(data['doc']==d)].sum()) for d in docs] for name in ('REF','COPY_TILT','TOKEN_PROGRAM','SWAPPED_VALUE')])
    rng=c.np.random.default_rng(9101);indices=rng.integers(0,len(docs),(2000,len(docs)))
    limits=c.np.quantile(gains[:,indices].sum(axis=2).min(axis=0),[.025,.975]).tolist();ciout[key]=limits
    assert c.np.max(c.np.abs(c.np.asarray(limits)-result[key]))<1e-8
gates={'sample':len(hit_templates)>=20 and len(hit_docs)>=8,
       'overall':all(independent['TRUE'].sum()>independent[k].sum() for k in ('REF','COPY_TILT','TOKEN_PROGRAM','SWAPPED_VALUE')),
       'past_only_newpair':all(independent['TRUE'][newpair].sum()>independent[k][newpair].sum() for k in ('REF','COPY_TILT','TOKEN_PROGRAM','SWAPPED_VALUE')),
       'overall_CI':ciout['overall_strongest_doc_CI_bits'][0]>0,
       'newpair_CI':ciout['newpair_strongest_doc_CI_bits'][0]>0,
       'unseen_generated_gain':float((independent['TRUE']-independent['REF'])[newgen].sum())>float((independent['COPY_TILT']-independent['REF'])[newgen].sum())}
assert gates==result['gates']
status='NO_SUPPORTED_VARIABLE_PROGRAM_IN_SCOPE' if not programs['TRUE'] else 'INCONCLUSIVE_VARIABLE_TRANSFER_SAMPLE' if not gates['sample'] else 'LIMITED_VARIABLE_BINDING_SIGNAL' if all(gates.values()) else 'NO_GAIN_IN_VARIABLE_BINDING_SCOPE'
assert status==result['status']
with c.np.load(c.B77/'PREDICTIONS.npz') as f:assert c.np.max(c.np.abs(f['COUNT_ROUTE']-independent['REF']))<1e-10
with c.np.load(c.B90/'PREDICTIONS.npz') as f:assert c.np.max(c.np.abs(f['COPY_TILT']-independent['COPY_TILT']))<1e-10
credit=c.old.credit(data,models['TRUE']);saved=c.load(c.H/'CREDIT.json')
for layer,values in credit['layers'].items():
    for k,v in values.items():assert abs(v-saved['layers'][layer][k])<1e-8
c.save('RELATION_DESCRIPTION.json',{'generated_noncopy_events':int(generated.sum()),'newpair_generated_events':int(newgen.sum()),'distinct_newpair_generated_templates':len(hit_templates),'distinct_newpair_generated_docs':len(hit_docs),'actually_TRAIN_unregistered_templates':sorted(actual_unseen_templates),'actually_TRAIN_unregistered_donors':sorted(actual_unseen_donors),'formal_output_event_classes':dict(formclasses),'same_template_multiple_EVAL_target_groups':sum(len(v)>1 for v in by_template.values()),'family_generated_feature_hits':dict(actual_counts),'newpair_hits':novelhits,'scope':'Posthoc fixed-model diagnosis only; formal preservation is not empirical/causal two-source contribution proof.'})
c.verify()
c.save('AUDIT.json',{'status':'PASS_EVAL_FIXED_COMPILER_AND_NATURAL_SCORE_SCOPE','rows':N,'all_EVAL_feature_incidences':active,'duplicate_output_feature_incidences':duplicate,'full_history_and_Unicode_Jamo_layers_checked':True,'raw_symbols_all_boundaries_nonHan_EOS':symbol_count,'documents':len(docs),'independent_incidence_logprob_error':maxlp,'independent_incidence_gradient_error':maxgradient,'normalization_error':maxnorm,'actual_target_scalar_probe_count':8,'actual_target_max_logprob_error':maxtarget,'direct_30boundary_word_probes':boundary_words,'direct_30boundary_max_logmass_error':maxmass,'independent_score_max_error':maxscore,'independent_bootstrap_CI_and_gate_replay':True,'REF_COPY_frozen_replayed':True,'TRAIN_raw_candidate_rank_not_reaudited':True,'internal_seconds':c.time.perf_counter()-start,'library_threads':c.threadpool_info()})
print('AUDIT PASS',N,active,'symbols',symbol_count,'seconds',c.time.perf_counter()-start,flush=True)
