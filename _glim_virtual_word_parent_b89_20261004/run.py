import core as c
import json,math,pickle,time
import numpy as np
from dataclasses import asdict
from collections import Counter

c.verify();started=time.perf_counter();registry=c.load(c.B71/'REGISTRY.json')
docs,offsets,data=c.train_documents();parents,fold=c.build_parents(docs,registry);entries,arraybytes=c.validate_parent_counts(parents)
parent=c.Parent(parents);D=c.boundary_distribution();boundary=sorted(D)
model=next(m for m in c.load(c.B77/'MODEL.json') if m['kind']=='COUNT_ROUTE')
records=c.load(c.B77/'TRAIN_RECORDS.json')
with np.load(c.B71/'TRAIN_CACHE.npz') as z:cached=z['p']
with np.load(c.B77/'TRAIN_L.npz') as z:L=z['L']
assert len(docs)==26 and len(records)==len(L)==10382
replay=[];contexts={};maxscalar=0.;active_checks=0;probe_counts=Counter();probes=[]
for doc,text in docs.items():
    state=c.State();root=offsets[doc]
    for pos,target in enumerate([*map(ord,text),c.EOS]):
        row=root+pos;on=c.active(state)
        assert int(data['y'][row])==target and on==bool(data['active'][row])
        if on:assert int(data['source'][row])==ord(state.raw_history[-1][-1])-0xac00;active_checks+=1
        p=parent.scalar(state,target,1-fold[doc]);error=abs(p-float(cached[row]));maxscalar=max(maxscalar,error)
        assert error<1e-12 and error/max(p,float(cached[row]))<1e-12
        replay.append(p)
        if state.prefix=='':
            contexts[(doc,pos)]=state
            if len(state.raw_history)>=2 and len(state.copy_history)>=2 and 1<=len(state.copy_history[-1])<=16 and probe_counts[fold[doc]]<16:
                probes.append({'doc':doc,'pos':pos,'mode':1-fold[doc],'state':asdict(state)})
                probe_counts[fold[doc]]+=1
        state=c.advance(state,target)
assert len(probes)==32 and list(probe_counts.values())==[16,16]
assert len(replay)==len(data['y'])
np.savez_compressed(c.H/'TRAIN_REPLAY.npz',p=np.array(replay))
with (c.H/'PARENTS.pkl').open('wb') as file:pickle.dump(parents,file,protocol=5)
c.save('PROBES.json',probes)
c.save('QUERY_FREEZE.json',{'PARENTS_sha256':c.sha(c.H/'PARENTS.pkl'),'PROBES_sha256':c.sha(c.H/'PROBES.json'),'provided_programs':c.PROGRAMS,'provided_theta':c.THETA,'natural_parameter_fits':0})
print('PARENT SCALAR REPLAY PASS',len(replay),flush=True)
maxword=0.;maxmatrix=0.;word_checks=0
for i,r in enumerate(records):
    doc,pos=int(r['doc']),int(r['pos']);state=contexts[(doc,pos)];mode=1-fold[doc]
    source=list(reversed(state.copy_history));assert source==r['sources']
    base=c.Parent.word(parent,state,r['w'],mode,[int(r['d'])]);lp=base['joint'][int(r['d'])]
    maxword=max(maxword,abs(lp-r['lp']));assert abs(lp-r['lp'])<1e-10 and abs(lp-L[i,0])<1e-10
    for distance in range(8):
        expected=lp if distance>=len(source) else math.log(D[int(r['d'])]) if source[distance]==r['w'] else -math.inf
        got=float(L[i,distance+1]);assert got==expected or abs(got-expected)<1e-10
    maxmatrix=max(maxmatrix,abs(lp-L[i,0]));word_checks+=1
print('WHOLEWORD REPLAY PASS',word_checks,flush=True)
output=[];maxbulk=0.;maxboundary=0.;maxzero=0.;maxfd=0.;maxnorm=0.;maxmixdifference=0.;querycount=0
for k,probe in enumerate(probes):
    state=c.state_from_json(probe['state']);source=state.copy_history[-1]
    words,native=c.tilt.outputs([source],c.PROGRAMS);selected=sorted({w for w in words if w is not None});querywords=sorted(set(selected+['','x🙂']))
    for mode in (probe['mode'],'CHAR_MIX'):
        before=parent.scalar_queries
        bulk,nodes=parent.bulk(state,querywords,mode,boundary);bulkqueries=parent.scalar_queries-before
        before=parent.scalar_queries
        individual={w:parent.word(state,w,mode,boundary) for w in querywords};singlequeries=parent.scalar_queries-before
        actual={w:c.mix_word(bulk[w],w,state,model,D) for w in querywords}
        for w in querywords:
            maxbulk=max(maxbulk,abs(bulk[w]['mass']-individual[w]['mass']))
            for d in boundary:
                maxbulk=max(maxbulk,abs(bulk[w]['joint'][d]-individual[w]['joint'][d]))
            sums=math.fsum(math.exp(v) for v in actual[w]['joint'].values());maxboundary=max(maxboundary,abs(sums-actual[w]['mass']))
        assert maxbulk<1e-12 and maxboundary<1e-12
        prepared={'outputs':words,'marginal':{w:actual[w]['mass'] for w in selected},'rest':c.outside_mass(bulk,selected,state,model)}
        assert abs(math.fsum([prepared['rest'],*prepared['marginal'].values()])-1)<1e-12
        z=c.tilt.lognormalizer(c.THETA,prepared);score=c.tilt.scores(c.THETA,prepared)
        normalized=prepared['rest']*math.exp(-z)+math.fsum(p*math.exp(score[w]-z) for w,p in prepared['marginal'].items())
        maxnorm=max(maxnorm,abs(normalized-1));assert maxnorm<1e-12
        zero=c.tilt.lognormalizer([0.]*5,prepared);maxzero=max(maxzero,abs(zero));assert maxzero<1e-12
        # Provided observation for gradient checking, not natural program training.
        target=selected[0];base_joint=math.exp(actual[target]['joint'][32]);loss,grad=c.tilt.nll_gradient(target,base_joint,c.THETA,prepared,.7)
        for j in range(5):
            hi=c.THETA.copy();lo=c.THETA.copy();hi[j]+=1e-5;lo[j]-=1e-5
            fd=(c.tilt.nll_gradient(target,base_joint,hi,prepared,.7)[0]-c.tilt.nll_gradient(target,base_joint,lo,prepared,.7)[0])/2e-5
            maxfd=max(maxfd,abs(fd-grad[j]));assert maxfd<1e-6
        if mode=='CHAR_MIX':
            for w in querywords:
                p0=parent.word(state,w,0,[32]);p1=parent.word(state,w,1,[32]);wrong=float(np.logaddexp(p0['joint'][32],p1['joint'][32])-math.log(2))
                maxmixdifference=max(maxmixdifference,abs(wrong-bulk[w]['joint'][32]))
        output.append({'probe':k,'mode':mode,'source':source,'outputs':words,'selected':selected,'query_words':querywords,
            'base':bulk,'R':actual,'prepared':prepared,'logZ':z,'normalization_error':abs(normalized-1),
            'provided_target':target,'gradient_with_ridge':grad,'bulk_scalar_queries':bulkqueries,
            'per_word_scalar_queries':singlequeries,'shared_prefix_nodes':nodes,'unshared_prefix_symbols':sum(map(len,querywords))})
        querycount+=len(querywords)
assert maxmixdifference>1e-8
# Parser and mixture counterexamples, independent of virtual probe selection.
s=c.State(raw_history=('가','나'),copy_history=('가','나'))
for y in map(ord,'가나! '):s=c.advance(s,y)
assert s.raw_history[-1]=='가나' and s.copy_history==('가','나')
s=c.State(raw_history=('가','나'),copy_history=('가','나'),prefix='가나다라')
assert c.active(s) and not c.active(c.advance(s,ord('마')))
c.save('VIRTUAL_QUERIES.json',output)
c.save('RESULT.json',{'status':'PASS_VIRTUAL_WORD_PARENT_INTERFACE','TRAIN_symbols_replayed':len(replay),'TRAIN_word_chunks_replayed':word_checks,
    'TRAIN_active_source_checked':active_checks,'parent_count_entries_checked':entries,'inherited_parent_array_bytes':arraybytes,
    'parent_scalar_max_error':maxscalar,'parent_word_logprob_max_error':maxword,'TRAIN_L_BASE_max_error':maxmatrix,
    'virtual_root_contexts':len(probes),'virtual_modes':2,'virtual_word_queries':querycount,'terminal_choices':len(boundary),
    'bulk_vs_single_max_error':maxbulk,'boundary_sum_vs_R_word_mass_max_error':maxboundary,
    'tilt_normalization_max_error':maxnorm,'theta_zero_logZ_max_error':maxzero,'gradient_finite_difference_max_error':maxfd,
    'wrong_word_mix_vs_character_mix_max_logprob_difference':maxmixdifference,'EOS_uniform_lower_bounds':parent.bounds,
    'same_root_only_prefix_sharing':True,'raw_COPY_history_divergence_counterexample':True,'fifth_glyph_activation_counterexample':True,
    'queries_without_parent_update':True,'virtual_parent_probability_calls':parent.scalar_queries,'parent_layer_lookups':parent.layer_lookups,
    'parent_string_count_reconstruction_only':True,'programs_and_roles_supplied':True,'natural_rule_selection_or_theta_training':False,
    'EVAL_or_protected_content_parsed':False,'natural_quality_total_cost_or_Transformer_claim':False,
    'stage2_percent':83,'goal_percent':0,'goal_active':True,'internal_seconds':time.perf_counter()-started})
print('VIRTUAL PARENT PASS',len(output),'gradient',maxfd,flush=True)
