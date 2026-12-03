"""Independent Counter/string paired-Fork selection and joint distribution audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,math,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
s=importlib.util.spec_from_file_location('b38_counter_reference',ROOT/'_glim_internal_read_b38_20261001/audit.py'); ref=importlib.util.module_from_spec(s); s.loader.exec_module(ref)

def cost(C,k,M,N,Q,root=False):
    Q=max(6,Q); factor=1 if root else C-1; source=0 if root else (C-1)*math.log2(M); output=1+factor*math.log2(Q)
    if k>1: output=1+math.log2(Q-1)+factor*math.log2(math.factorial(Q)/(math.factorial(k)*math.factorial(Q-k)))
    count=C*k; return source+output+max(count*math.log2(3)+math.log2(N),count*math.log2(N)/2)+1

def subset_table(Q): return [(j,) for j in range(Q)]+list(itertools.combinations(range(Q),2))

def root_check(R,V,saved):
    _,G,H=ref.moment(R,np.zeros(R['n'],dtype=np.uint8)); theta=ref.theta(G,H)[0]; gains=np.asarray([ref.ll(theta[j],s).sum() for j,s in enumerate(V['info'])]); entries=saved['entries']; best=None; score=0.; table=subset_table(len(gains)); assert len(table)==len(entries)
    for si,(js,e) in enumerate(zip(table,entries)):
        charge=cost(1,len(js),1,R['n'],len(gains),True); gain=float(sum(gains[j] for j in js)); value=gain-charge
        assert e['subset_index']==si and e['queries']==list(js) and abs(charge-e['penalty_bits'])<1e-10 and abs(gain-e['select_gain_bits'])<1e-6 and abs(value-e['score_bits'])<1e-6
        if e['score_bits']>score+1e-9: best=si; score=e['score_bits']
    js=[] if best is None else list(table[best]); assert saved['queries']==js and saved['subset_index']==best
    assert np.allclose(theta,saved['all_theta_inner'],atol=1e-10,rtol=0) and np.allclose(gains,saved['all_select_gain_bits'],atol=1e-6,rtol=0) and np.allclose(theta[js],saved['theta_inner'],atol=1e-10,rtol=0)
    assert abs(saved['select_gain_bits']-(entries[best]['select_gain_bits'] if best is not None else 0))<1e-6
    return dict(queries=js,select_gain_bits=saved['select_gain_bits'])

def expected_ranks(N,G,H,M,allN):
    Q=N.shape[1]; theta=ref.theta(G,H); gain=(G*theta-.5*(H+1)*theta**2).sum(axis=0)/math.log(2); table=subset_table(Q); out=np.full(len(table),np.nan)
    mask=N!=0; count=mask.sum(axis=0); supported=(count>=2)&np.all((N==0)|(N>=512),axis=0)
    for c in (2,3,4):
        js=np.flatnonzero(supported&(count==c)); out[js]=gain[js]-cost(c,1,M,allN,Q)
    aa=np.asarray([a for a,b in table[Q:]]); bb=np.asarray([b for a,b in table[Q:]]); union=(mask[:,aa]|mask[:,bb]).sum(axis=0); valid=supported[aa]&supported[bb]
    for c in (2,3,4):
        ix=np.flatnonzero(valid&(union==c)); out[Q+ix]=gain[aa[ix]]+gain[bb[ix]]-cost(c,2,M,allN,Q)
    return out,theta

def selection(X,V,candidates,R,RV,root,model,scan):
    assert ref.ref.sha(HERE/scan['rank_archive'])==scan['rank_sha256']; ranks=np.load(HERE/scan['rank_archive'],allow_pickle=False); Q=len(R['info']); table=subset_table(Q); assert ranks.shape==(len(candidates),len(table)) and ranks.nbytes==scan['rank_array_bytes']
    flat=np.flatnonzero(np.isfinite(ranks)); ci=flat//len(table); si=flat%len(table); values=ranks.reshape(-1)[flat]; order=np.lexsort((si,ci,-values)); short=sorted((int(ci[j]),int(si[j])) for j in order[:24]); needed={c for c,s in short}; moments={}
    for i,fs in enumerate(candidates):
        N,G,H=ref.moment(R,ref.reference.code(X,fs)); row,coef=expected_ranks(N,G,H,len(candidates),len(X)); assert np.array_equal(np.isnan(row),np.isnan(ranks[i])) and np.allclose(row,ranks[i],atol=1e-6,rtol=0,equal_nan=True)
        if i in needed: moments[i]=(N,G,H,coef)
    assert int(np.isfinite(ranks[:,:Q]).sum())==scan['eligible_single_pairs'] and int(np.isfinite(ranks[:,Q:]).sum())==scan['eligible_joint_pairs']; assert len(flat)==scan['eligible_rules'] and len(table)==scan['registered_subset_count'] and len(candidates)==scan['candidate_count'] and scan['shortlist_limit']==24 and len(scan['shortlist'])==len(short)
    winner=None; best=0.
    for (ci,si),e in zip(short,scan['shortlist']):
        N,G,H,coef=moments[ci]; js=table[si]; union=np.flatnonzero(np.any(N[:,js]>0,axis=1)); c=cost(len(union),len(js),len(candidates),len(X),Q); group=ref.reference.code(V,candidates[ci]); gain=float(sum(ref.ll(coef[group[RV['info'][j]['rows']],j],RV['info'][j]).sum() for j in js)); score=gain-root['select_gain_bits']-c
        assert e['candidate_index']==ci and e['subset_index']==si and e['queries']==list(js) and e['present']==union.tolist()
        assert np.allclose(coef[:,js],e['theta_inner'],atol=1e-10,rtol=0) and abs(e['rank_bits']-ranks[ci,si])<1e-10 and abs(e['penalty_bits']-c)<1e-10 and abs(e['select_gain_bits']-gain)<1e-6 and abs(e['score_bits']-score)<1e-6
        if e['score_bits']>best+1e-9: best=e['score_bits']; winner=(ci,si)
    if model['features'] is None: assert winner is None
    else: assert winner==(model['candidate_index'],model['subset_index']) and model['features']==list(candidates[winner[0]])
    return dict(candidate_count=len(candidates),single_rules=scan['eligible_single_pairs'],joint_rules=scan['eligible_joint_pairs'],exact_select_rules=len(short),best_score_bits=best)

def ratio(model,X,R):
    out=np.ones(R['n']); group=np.zeros(R['n'],dtype=np.uint8) if model['features'] is None else ref.reference.code(X,model['features']); coefficients=np.asarray(model['theta'])
    for k,j in enumerate(model['queries']):
        s=R['info'][j]; out[s['rows']]*=np.exp2(ref.ll(coefficients[group[s['rows']],k],s))
    return out

def refit_check(model,X,R,root):
    js=model['queries']
    if model['features'] is None: assert js==root['queries']
    if not js: assert model['theta']==[[],[],[],[]]; return
    group=np.zeros(R['n'],dtype=np.uint8) if model['features'] is None else ref.reference.code(X,model['features']); N,G,H=ref.moment(R,group); theta=ref.theta(G,H)[:,js]
    if model['features'] is None: assert np.allclose(model['theta'],np.tile(theta[0],(4,1)),atol=1e-10,rtol=0)
    else: assert np.array_equal(N[:,js],model['moment_N']) and np.allclose(G[:,js],model['moment_G'],atol=1e-6,rtol=0) and np.allclose(H[:,js],model['moment_H'],atol=1e-6,rtol=0) and np.allclose(theta,model['theta'],atol=1e-10,rtol=0)

def normalization(data,rows,tables,pool,nodes,order,saved,words,books,result):
    checks=0
    for row in rows:
        y=np.arange(0xac00,0xd7a4); p=np.full(11172,ref.ref.UNIFORM); outside=(0x110000-2048+1-11172)*ref.ref.UNIFORM
        for name,alpha in zip(ref.NAMES,ref.ALPHA):
            counts,totals=tables[name]; a=0 if name=='U' else int(ref.ref.address(data,name)[row]); total=totals.get(a,0); c=np.asarray([counts.get((a,int(v)),0) for v in y]); outside=(total-int(c.sum())+alpha*outside)/(total+alpha); p=(c+alpha*p)/(total+alpha)
        assert np.all(p>0) and abs(p.sum()+outside-1)<1e-12
        for name,model in saved['models'].items():
            group=0
            if model['features'] is not None:
                variant,_=ref.prior.CONFIG[name]; X,_=ref.prior.independent_features(data,np.asarray([row]),words,variant,books); group=int(ref.reference.code(X,model['features'])[0])
            q=p.copy()
            for k,j in enumerate(model['queries']):
                ni=pool[j]; lo,hi,mid=map(int,nodes[ni,:3]); left,right=order[lo:mid],order[mid:hi]; b=p[right].sum()/(p[left].sum()+p[right].sum()); v=model['theta'][group][k]; z=(1-b)+b*math.exp(v); q[left]/=z; q[right]*=math.exp(v)/z
            assert np.all(q>0) and abs(q.sum()+outside-1)<1e-12
            gamma=result['gate'][name]['gamma'][int(data['q'][row])]; mixed=(1-gamma)*p+gamma*q; assert np.all(mixed>0) and abs(mixed.sum()+outside-1)<1e-12; checks+=1
    return dict(contexts=len(rows),models=9,full_joint_cases=checks,positive=True,outside_parent_preserved=True)

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(ref.ref.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8')); choice=json.loads((HERE/'INNER_SELECTION.json').read_text(encoding='utf8'))
    assert ref.ref.sha(HERE/'MODEL.json')==result['model_sha256'] and ref.ref.sha(HERE/'INNER_SELECTION.json')==result['inner_selection_sha256'] and ref.ref.sha(HERE/'OUTPUT_SUBSETS.npy')==result['output_subsets_sha256']
    prev=json.loads((ROOT/'_glim_internal_read_b38_20261001/RESULT.json').read_text(encoding='utf8')); assert ref.ref.sha(ROOT/'_glim_internal_read_b38_20261001/RESULT.json')==result['previous_B38_result_sha256']
    assert choice['root']==saved['root_inner']
    for name,c in choice['choices'].items():
        model=saved['models'][name]
        if c is None: assert model['features'] is None
        else: assert all(model[k]==v for k,v in c.items())
    proof=result['prerequisites']; assert proof['status']=='PASS' and all(proof[k] for k in ('distributed_joint_selected','single_cost_original_plus_flag','absent_union_charged','min512_preserved','NULL_and_known_rejected','fixed_parent_compose')); assert proof['nested_joint_logsum_error']<1e-12
    for C in (2,3,4): assert abs(cost(C,1,1190,67390,16)-ref.cost(C,1190,67390,16)-1)<1e-12
    theta=250/1251; single=4000*(.55*math.log2(math.exp(theta)/(.5+.5*math.exp(theta)))+.45*math.log2(1/(.5+.5*math.exp(theta))))
    assert single<ref.cost(2,1190,20000,6) and 2*single>cost(2,2,1190,20000,6)
    data,words,meta=ref.ref.reconstruct(); assert meta==result['metadata']==prev['metadata']; books=ref.ref.books(); codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes,order,rank=codec['nodes'],codec['order'],codec['rank']; reps=codec['reps']
    expected_order=sorted(range(11172),key=lambda i:tuple(books['TRUE'][i][-1-int(b)] for b in reps)); assert np.array_equal(order,expected_order)
    groups={}
    for di,d in enumerate(meta['documents']):
        if d['part']==0: groups.setdefault(d['author'],[]).append(di)
    td=[]; vd=[]
    for author,ids in sorted(groups.items()):
        ids.sort(key=lambda i:meta['documents'][i]['id']); cut=max(1,int(.8*len(ids))); td.extend(ids[:cut]); vd.extend(ids[cut:])
    assert td==result['inner_fit_doc_indices'] and vd==result['inner_select_doc_indices']
    tr=np.flatnonzero(np.isin(data['doc'],td)); vr=np.flatnonzero(np.isin(data['doc'],vd)); g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2); ta=tr[data['q'][tr]>=0]; va=vr[data['q'][vr]>=0]; ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]; pd=np.flatnonzero(data['q'][dev]>=0)
    pool,support=ref.independent_pool(data,ta,nodes,rank); assert pool==result['output_pool']==saved['output_pool']==prev['output_pool'] and support==result['pool_support']; output=np.load(HERE/'OUTPUT_SUBSETS.npy',allow_pickle=False); expected=np.asarray([(js[0],js[1] if len(js)>1 else -1) for js in subset_table(len(pool))],dtype=np.int16); assert np.array_equal(output,expected)
    inner=ref.reference.build(data,tr); tables=ref.reference.build(data,g)
    for label,ts in (('INNER',inner),('GROW',tables)):
        filename='TABLES_'+label+'.npz'; assert ref.ref.sha(HERE/filename)==result['parent_archives_sha256'][filename]; arc=np.load(HERE/filename,allow_pickle=False)
        for name,(counts,totals) in ts.items(): ref.ref.verify_table(counts,arc,name)
        size={n:16*sum(0xac00<=y<=0xd7a3 for (a,y) in ts[n][0])+8 for n in ref.NAMES}; assert size==result['costs'][label.lower()+'_index_bytes']; assert sum(16*(len(c)+len(t)) for c,t in ts.values())==result['costs']['parent_'+label.lower()+'_arrays']
    ip=ref.projections(inner,nodes,pool,rank); gp=ref.projections(tables,nodes,pool,rank); R=ref.relations(data,ta,ip,nodes,pool,rank); V=ref.relations(data,va,ip,nodes,pool,rank); RG=ref.relations(data,ga,gp,nodes,pool,rank); RC=ref.relations(data,ca,gp,nodes,pool,rank); RD=ref.relations(data,da,gp,nodes,pool,rank); del ip,gp,inner
    root=root_check(R,V,saved['root_inner']); bd=ref.reference.base_p(data,dev,tables); predictions=dict(bd); proofs={}
    for name in ('BASE','RECENT','PAIR'): assert abs((-np.log2(bd[name])).mean()-prev['metrics'][name]['bpc'])<1e-12
    for name in ('ROOT',*ref.prior.CONFIG):
        model=saved['models'][name]; Xg=Xc=Xd=None
        if name!='ROOT':
            variant,joint=ref.prior.CONFIG[name]; Xf,defs=ref.prior.independent_features(data,ta,words,variant,books); Xv,_=ref.prior.independent_features(data,va,words,variant,books); candidates=ref.prior.registered(defs,variant,joint); assert defs==saved['definitions'][name]
            proofs[name]=selection(Xf,Xv,candidates,R,V,root,model,saved['scans'][name]); del Xf,Xv
            Xg,_=ref.prior.independent_features(data,ga,words,variant,books); Xc,_=ref.prior.independent_features(data,ca,words,variant,books); Xd,_=ref.prior.independent_features(data,da,words,variant,books)
        assert len(model['queries'])<=2 and np.asarray(model['theta']).size<=8; refit_check(model,Xg,RG,root)
        cr=ratio(model,Xc,RC); dr=ratio(model,Xd,RD); cq=data['q'][ca]; evidence=np.asarray([np.log2(cr[cq==q]).sum() for q in range(5)]); gamma=1/(1+np.exp2(np.clip(10-evidence,-1023,1023)))
        assert np.allclose(evidence,result['gate'][name]['evidence_bits'],atol=1e-7,rtol=0) and np.allclose(gamma,result['gate'][name]['gamma'],atol=1e-9,rtol=0)
        raw=bd['RECENT'].copy(); raw[pd]*=dr; assert abs((-np.log2(raw)).mean()-result['raw_bpc'][name])<1e-10
        final=bd['RECENT'].copy(); final[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*dr; predictions[name]=final
        if name in ('TRUE_JOINT','UNDIR_JOINT'):
            Xs,_=ref.prior.independent_features(data,da,words,variant,books,True); swapped=bd['RECENT'].copy(); swapped[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*ratio(model,Xs,RD)
            if name=='TRUE_JOINT': predictions['SWAP']=swapped
            else: assert np.array_equal(Xs,Xd) and np.array_equal(swapped,final)
        del Xg,Xc,Xd
        print('Verified '+name,flush=True)
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0)); novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])]); newids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    counts=dict(grow_symbols=len(g),inner_fit_symbols=len(tr),inner_select_symbols=len(vr),inner_fit_active=len(ta),inner_select_active=len(va),dev_symbols=len(dev),dev_documents=len(set(data['doc'][dev])),dev_author_keys=2,new_word_positions=int(novel.sum()),new_word_documents=len(set(data['doc'][dev][novel])),new_word_values=len(newids),new_word_nonempty_positions=int((novel&(data['q'][dev]>0)).sum())); assert counts==result['counts']==prev['counts']
    input_pass=counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and counts['new_word_documents']>=8 and len(newids)>=20 and counts['new_word_nonempty_positions']>=200; assert bool(input_pass)==result['input_pass']
    # Reuse only the independent metric/CI formula from B40, not its model learner.
    spec=importlib.util.spec_from_file_location('independent_metric_equations',ROOT/'_glim_crossfit_credit_b40_20261001/audit.py'); metrics=importlib.util.module_from_spec(spec); spec.loader.exec_module(metrics); metrics.verify_metrics(predictions,result,data,dev,novel,saved)
    norm=normalization(data,[int(ca[0]),int(ca[-1]),int(da[0]),int(da[-1])],tables,pool,nodes,order,saved,words,books,result)
    assert result['costs']['source_inner_cache_array_bytes_all_books']==len(words)*(58+58+58+68) and result['costs']['source_endpoint_cache_array_bytes_all_books']==2*len(words)*(58+58+58+68)
    payload={n:sum(4+(len(w)*(68 if n=='JAMO' else 58)+7)//8 for w in words) for n in books}; assert payload==result['costs']['source_state_payload_bytes_all_books']
    relationbytes=sum(sum(s[k].nbytes for k in ('rows','b','t'))+2*s['b'].nbytes for RR in (R,V,RG,RC,RD) for s in RR['info']); assert relationbytes==result['costs']['relation_arrays_bytes']
    source=result['source_prerequisites']; assert source['status']=='PASS' and all(source[k] for k in ('independent_string_views','old_feature_and_candidate_prefix_exact','missing_n0_n1_n2_zero','full_state_roundtrip','long_internal_position','B37_internal_separation','actual_new_family_synthetic_source_selected','NULL_no_source','UNDIR_swap_exact'))
    out=dict(status='PASS',independent_Counter_parents=True,source_string_registry=True,all_single_joint_ranks_and_selection=proofs,ROOT_up_to_two=True,refit_CAL_DEV_CI_gates=True,normalization=norm,UNDIR_swap_exact=True,costs_included=True,result_sha256=ref.ref.sha(HERE/'RESULT.json')); (HERE/'AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
