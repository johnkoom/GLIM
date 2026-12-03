"""Discover responses on A13, freeze, then score full exposed B13 raw text."""
import core as c
import time
import fixtures
start=time.perf_counter();c.verify();book=c.codec();reps=c.rep_codes(book)
c.save('FIXTURES.json',fixtures.check(c))
with c.np.load(c.H/'TRAIN.npz',allow_pickle=False) as ar:
    meta=ar['meta'].copy();p0=ar['p0'].copy();pairs=ar['pairs'].copy()
y=meta[:,4];rows={};pools={}
for rep in ('TRUE','SHUFFLE','JAMO'):
    z,q=c.bit_rows(meta,reps[rep],15 if rep=='JAMO' else 58)
    rows[rep]=(z,q);pools[rep]=c.shortlist(z,q,pairs)
assert all(pools.values())
trz,trq=rows['TRUE']
source_bits=sorted(c.unique_bits(trz),key=lambda b:(-min(int(trz[:,b].sum()),len(trz)-int(trz[:,b].sum())),b))[:8]
context_bits=sorted(c.unique_bits(trq),key=lambda b:(-int(c.np.count_nonzero(trq[pairs[:,0],b]!=trq[pairs[:,1],b])),b))[:8]
discovery={};selected={};fit_count=0
for family in c.FAMILIES:
    rep=family.split('_')[-1] if family.startswith('CONDITIONAL_') else 'TRUE'
    zb,qb=rows[rep]
    if family=='SOURCE_ONLY':conditions=[{'source_bit':b,'context_bit':0} for b in source_bits]
    elif family=='CONTEXT_ONLY':conditions=[{'source_bit':0,'context_bit':b} for b in context_bits]
    else:conditions=pools[rep]
    candidates=[]
    for pred in conditions:
        z=zb[:,pred['source_bit']];q=qb[:,pred['context_bit']]
        if family=='CONTEXT_ONLY':z=c.np.zeros(len(z),dtype=c.np.int8)
        G=1 if family=='CONTEXT_ONLY' else 2
        projection,components,ranks=c.graph_projection(z,q,y,pairs,G)
        info={}
        if family.startswith('CONDITIONAL_') or family=='CONTEXT_ONLY':
            fn,info=c.conditional_fun(p0,y,pairs,z,q,G)
        else:
            if family=='SOURCE_ONLY':X=c.np.column_stack((1-z,z)).astype(float);projection=c.np.eye(38)
            elif family=='ADDITIVE':X=c.np.column_stack((z-.5,q-.5));projection=c.np.eye(38)
            else:X=c.np.column_stack(((1-z)*(q-.5),z*(q-.5)))
            fn=c.raw_fun(p0,y,X,projection)
        fit=c.fit(fn,G*19,projection);fit_count+=1
        fit.update(family=family,representation=rep,source_bit=int(pred['source_bit']),context_bit=int(pred['context_bit']),
          graph_components=components,graph_ranks=ranks,conditional_info=info,
          applied_projection_rank=int(round(c.np.trace(projection))))
        candidates.append(fit)
    chosen=min(candidates,key=lambda r:(round(r['objective'],9),r['source_bit'],r['context_bit']))
    discovery[family]=candidates;selected[family]=chosen
assert fit_count<=56
c.save('DISCOVERY.json',{'pools':pools,'models':discovery,'fits':fit_count,'selection':'total registered objective plus ridge; no B scoring'})
c.save('MODEL.json',{'arms':c.ARMS,'selected':selected,'representation_seed':c.SEED,'ridge':c.RIDGE})
c.save('MODEL_FREEZE.json',{'files':{n:c.sha(c.H/n) for n in ['MODEL.json','DISCOVERY.json','TRAIN.npz']},'B_scored_before_freeze':False})
c.save('DEPLOYMENT_TRUE.json',selected['CONDITIONAL_TRUE'])
reloaded=c.load(c.H/'DEPLOYMENT_TRUE.json');assert reloaded==selected['CONDITIONAL_TRUE']
for glyph in range(0xac00,0xd7a4):
    for bit in (reloaded['source_bit'],reloaded['context_bit']):
        assert c.equivalent_jamo_bit(book,glyph,bit)==((book['native58'][glyph-0xac00]>>bit)&1)
training_seconds=time.perf_counter()-start
proj,groups=c.legal_baseline();docs=c.documents(c.B)
prob=[];records=[];new_words=set();wordsA=set();equivalent_queries=0;equivalence_error=0.
for vals in c.documents(c.A).values():
    s=''
    for value in vals:
        if value==c.EOS or chr(value).isspace():wordsA.add(s);s=''
        else:s+=chr(value)
for d in sorted(c.B):
    s=(c.START,c.START,(),());word_at={};w='';begin=0
    for pos,value in enumerate(docs[d]):
        if value==c.EOS or chr(value).isspace():
            for k in range(begin,pos+1):word_at[k]=w
            w='';begin=pos+1
        else:w+=chr(value)
    for pos,value in enumerate(docs[d]):
        base=c.fixed.prior(proj,s,value);r=base[0]
        common=c.fixed.structured(groups.get(c.fixed.CODE[s[1]-0xac00]&c.fixed.MASK),value,base) if c.fixed.active(s) and c.fixed.han(value) else r
        fixed=.5*r+.5*common
        ps=[fixed]*len(c.ARMS);enabled=c.eligible(s) and c.fixed.han(value)
        if enabled:
            source,context=c.source_context(s);b0=c.p0_C(proj,groups,s);C=(value-0xac00)//588
            for i,family in enumerate(c.FAMILIES,1):
                model=selected[family];z,q=c.code_bits(model,source,context,reps)
                delta=c.shift(model,z,q);delta-=delta.max();multipliers=c.np.exp(delta)
                factor=multipliers[C]/float(b0@multipliers)
                ps[i]=.5*r+.5*common*factor
            primary=selected['CONDITIONAL_TRUE']
            zz=c.equivalent_jamo_bit(book,source,primary['source_bit']);qq=c.equivalent_jamo_bit(book,context,primary['context_bit'])
            effect=c.shift(primary,zz,qq);scale=c.np.exp(effect-effect.max())
            equivalent=.5*r+.5*common*scale[C]/float(b0@scale)
            error=abs(equivalent-ps[c.ARMS.index('CONDITIONAL_TRUE')]);equivalence_error=max(equivalence_error,error)
            assert error<1e-15;equivalent_queries+=1
        assert all(0<x<=1 for x in ps)
        if not c.fixed.han(value) or not c.fixed.active(s):assert all(x==r for x in ps)
        prob.append(ps);records.append([d,pos,value,int(enabled),int(word_at[pos] not in wordsA)])
        s=c.P.advance(s,value)
prob=c.np.asarray(prob);records=c.np.asarray(records,dtype=c.np.int32)
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=prob,meta=records)
loss=-c.np.log2(prob);total=loss.sum(axis=0)
bydoc=c.np.array([loss[records[:,0]==d].sum(axis=0) for d in sorted(c.B)])
samples=bydoc[c.np.random.default_rng(c.SEED).integers(0,13,(2000,13))].sum(axis=1)
primary=c.ARMS.index('CONDITIONAL_TRUE');refs=[i for i in range(len(c.ARMS)) if i!=primary]
ci=c.np.quantile(samples[:,refs].min(axis=1)-samples[:,primary],[.025,.975]).tolist()
gains=(total-total[primary])/len(prob)
gate=all(gains[i]>=.002 for i in refs) and ci[0]>0
scope={}
for name,mask in [('new_input_word',records[:,4]==1),('response_active',records[:,3]==1)]:
    scope[name]={'symbols':int(mask.sum()),'bits':loss[mask].sum(axis=0).tolist()}
c.save('RESULT.json',{'verdict':'LIMITED_DEVELOPMENT_SIGNAL' if gate else 'NO_GAIN_IN_CONDITIONAL_RESPONSE_SCOPE',
   'arms':c.ARMS,'symbols':len(prob),'bits':total.tolist(),'bpc':(total/len(prob)).tolist(),
   'doc_ids':sorted(c.B),'doc_bits':bydoc.tolist(),'primary_gains_bpc':gains.tolist(),
   'strongest_doc_ci':ci,'quality_gate':bool(gate),'groups':scope,'fit_count':fit_count,
   'training_seconds_internal':training_seconds,'seconds_internal':time.perf_counter()-start,
   'new_document_validation':False,'stage2_checklist':'83% (5/6)','whole_goal_achieved':False})
common_files=[c.ROOT/'_glim_conditional_fields_b114_20261006'/name for name in ['PARENT.json','MODEL.json','CODEC.json']]
c.save('COST.json',{'common_cached_baseline_files':[{'path':str(p),'bytes':p.stat().st_size,'sha256':c.sha(p)} for p in common_files],
   'common_files_include_comparison_tables':True,'primary_additional_deployment_bytes':(c.H/'DEPLOYMENT_TRUE.json').stat().st_size,
   'training_offsets_bytes':(c.H/'TRAIN.npz').stat().st_size,'all_comparison_models_bytes':(c.H/'MODEL.json').stat().st_size,
   'stored_primary_reload_exact':True,'equivalent_jamo_legal_codes':11172,'equivalent_queries':equivalent_queries,
   'equivalent_probability_max_error':equivalence_error,'encoding_query_normalization_in_run_watch':True,
   'full_baseline_original_training_cost_repeated':False,'speed_or_energy_advantage_measured':False,
   'cost_scope':'Cached baseline plus new training/preparation/read/storage. Not a new full-LM cost benchmark.'})
c.verify()
for n,v in c.load(c.H/'MODEL_FREEZE.json')['files'].items():assert c.sha(c.H/n)==v
print(c.load(c.H/'RESULT.json')['verdict']);print(dict(zip(c.ARMS,(total/len(prob)).tolist())))
