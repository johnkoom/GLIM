"""Independent Counter/string audit of legal Forks, residual credit and whole LM score."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
s=importlib.util.spec_from_file_location('b31_counter',ROOT/'_glim_normalized_residual_b31_20261001/audit.py'); reference=importlib.util.module_from_spec(s); s.loader.exec_module(reference)
si=importlib.util.spec_from_file_location('b38_string_source',HERE/'input_reference.py'); prior=importlib.util.module_from_spec(si); si.loader.exec_module(prior); ref=reference.ref
NAMES=('U','c1','c2','u','RECENT'); ALPHA=(1,16,16,32,32)
def independent_pool(data,rows,nodes,rank):
    support=[]; targets=data['y'][rows]; han=(targets>=0xac00)&(targets<=0xd7a3); dense=np.zeros(11172,dtype=np.int64)
    for y in targets[han]: dense[rank[int(y)-0xac00]]+=1
    cumul=np.append(0,np.cumsum(dense))
    for i,n in enumerate(nodes):
        lo,hi,mid=map(int,n[:3])
        if mid<0: continue
        left=int(cumul[mid]-cumul[lo]); right=int(cumul[hi]-cumul[mid]); support.append(dict(node=i,left=left,right=right,total=left+right))
    eligible=sorted((v for v in support if v['total']>=2048 and v['left']>=512 and v['right']>=512),key=lambda v:(-min(v['left'],v['right']),-v['total'],v['node']))
    return [v['node'] for v in eligible[:16]],dict(all_support=support,eligible=eligible,pool_limit=16)
def projections(tables,nodes,pool,rank):
    ids=[child for ni in pool for child in (int(nodes[ni,3]),int(nodes[ni,4]))]; out={}
    for name in NAMES:
        counts,totals=tables[name]; addresses=sorted(totals); lookup={a:i for i,a in enumerate(addresses)}; fields=np.zeros((len(addresses),len(ids)),dtype=np.int64)
        han=[(lookup[a],rank[y-0xac00],n) for (a,y),n in counts.items() if 0xac00<=y<=0xd7a3]
        a=np.asarray([v[0] for v in han]); r=np.asarray([v[1] for v in han]); weights=np.asarray([v[2] for v in han])
        for j,ni in enumerate(ids):
            lo,hi=nodes[ni,:2]; keep=(r>=lo)&(r<hi); fields[:,j]=np.bincount(a[keep],weights=weights[keep],minlength=len(addresses)).astype(np.int64)
        out[name]=(lookup,fields,np.asarray([totals[a] for a in addresses]))
    return out
def relations(data,rows,project,nodes,pool,rank):
    y=data['y'][rows]; r=np.asarray([int(rank[v-0xac00]) if 0xac00<=v<=0xd7a3 else -1 for v in y]); info=[]
    for j,ni in enumerate(pool):
        lo,hi,mid=map(int,nodes[ni,:3]); members=np.flatnonzero((r>=lo)&(r<hi)); dr=rows[members]; left,right=map(int,nodes[ni,[3,4]])
        p=np.tile(np.asarray([nodes[left,1]-nodes[left,0],nodes[right,1]-nodes[right,0]])*ref.UNIFORM,(len(members),1))
        for name,alpha in zip(NAMES,ALPHA):
            look,counts,totals=project[name]; a=np.zeros(len(dr),dtype=np.int64) if name=='U' else ref.address(data,name)[dr]
            indexes=np.asarray([look.get(int(v),-1) for v in a]); valid=indexes>=0; n=np.zeros(len(dr),dtype=np.int64); c=np.zeros((len(dr),2)); n[valid]=totals[indexes[valid]]; c[valid]=counts[indexes[valid],2*j:2*j+2]
            active=data['q'][dr]>=0 if name in ('u','RECENT') else np.ones(len(dr),dtype=bool); p[active]=(c[active]+alpha*p[active])/(n[active,None]+alpha)
        b=p[:,1]/(p[:,0]+p[:,1]); t=(r[members]>=mid).astype(float); info.append(dict(rows=members,b=b,t=t))
    return dict(n=len(rows),info=info)
def moment(R,group):
    N=np.zeros((4,len(R['info'])),dtype=np.int64); G=np.zeros_like(N,dtype=float); H=G.copy()
    for j,s in enumerate(R['info']):
        g=group[s['rows']]; observed=np.bincount(g,weights=s['t'],minlength=4); predicted=np.bincount(g,weights=s['b'],minlength=4)
        N[:,j]=np.bincount(g,minlength=4); G[:,j]=observed-predicted; H[:,j]=predicted-np.bincount(g,weights=s['b']**2,minlength=4)
    return N,G,H
def theta(G,H): return np.minimum(1,np.maximum(-1,G/(H+1)))
def ll(coef,s):
    mult=np.exp(coef); return np.log2(np.where(s['t'],mult,1)/((1-s['b'])+s['b']*mult))
def cost(k,M,N,Q):
    Q=max(6,Q); return max((k-1)*math.log2(M*Q)+k*math.log2(3)+math.log2(N)+1,(k-1)*math.log2(M*Q)+k*.5*math.log2(N)+1)
def select_audit(X,V,candidates,R,RV,root,model,scan):
    proposals=[]; moments={}; Q=len(R['info'])
    for ci,fs in enumerate(candidates):
        N,G,H=moment(R,reference.code(X,fs)); coef=theta(G,H); moments[ci]=(N,G,H,coef)
        for j in range(Q):
            present=np.flatnonzero(N[:,j]); saved=scan['all_ranks'][ci][j]
            if len(present)<2 or N[present,j].min()<512: assert saved is None; continue
            c=cost(len(present),len(candidates),len(X),Q); rank=float((G[:,j]*coef[:,j]-.5*(H[:,j]+1)*coef[:,j]**2).sum()/math.log(2)-c)
            assert abs(rank-saved)<1e-6; proposals.append((saved,ci,j,c))
    assert len(proposals)==scan['eligible_pairs'] and scan['shortlist_limit']==24
    proposals.sort(key=lambda x:(-x[0],x[1],x[2])); short=sorted(proposals[:24],key=lambda x:(x[1],x[2])); assert len(short)==len(scan['shortlist'])
    best=0.; winner=None
    for (_,ci,j,c),e in zip(short,scan['shortlist']):
        assert e['candidate_index']==ci and e['query']==j
        N,G,H,coef=moments[ci]; assert np.allclose(coef[:,j],e['theta_inner'],atol=1e-10,rtol=0) and np.flatnonzero(N[:,j]).tolist()==e['present']
        code=reference.code(V,candidates[ci])[RV['info'][j]['rows']]; gain=float(ll(coef[code,j],RV['info'][j]).sum()); score=gain-root['select_gain_bits']-c
        assert abs(c-e['penalty_bits'])<1e-10 and abs(gain-e['select_gain_bits'])<1e-6 and abs(score-e['score_bits'])<1e-6
        if score>best+1e-9: best=score; winner=(ci,j)
    if model['features'] is None: assert winner is None
    else: assert (model['candidate_index'],model['query'])==winner and model['features']==list(candidates[winner[0]])
    return dict(candidate_count=len(candidates),eligible_pairs=len(proposals),exact_select_pairs=len(short),best_score_bits=best)
def ratio(model,X,R):
    out=np.ones(R['n']); j=model['query']
    if j is None: return out
    s=R['info'][j]; groups=np.zeros(len(s['rows']),dtype=np.uint8) if model['features'] is None else reference.code(X,model['features'])[s['rows']]
    out[s['rows']]=np.exp2(ll(np.asarray(model['theta'])[groups],s)); return out
def normalization(data,rows,tables,pool,nodes,order,saved,words,cb):
    checks=0
    for row in rows:
        targets=np.arange(0xac00,0xd7a4); p=np.full(11172,ref.UNIFORM); outside=(0x110000-2048+1-11172)*ref.UNIFORM
        for n,alpha in zip(NAMES,ALPHA):
            if n in ('u','RECENT') and data['q'][row]<0: continue
            c,total=tables[n]; a=0 if n=='U' else int(ref.address(data,n)[row]); t=total.get(a,0)
            cnt=np.asarray([c.get((a,int(y)),0) for y in targets]); outside=(t-int(cnt.sum())+alpha*outside)/(t+alpha); p=(cnt+alpha*p)/(t+alpha)
        assert np.all(p>0) and abs(p.sum()+outside-1)<1e-12
        for name,model in saved['models'].items():
            value=0.
            if model['query'] is not None:
                if model['features'] is None: group=0
                else:
                    variant,_=prior.CONFIG[name]; X,_=prior.independent_features(data,np.asarray([row]),words,variant,cb); group=int(reference.code(X,model['features'])[0])
                value=model['theta'][group]
                ni=pool[model['query']]; lo,hi,mid=map(int,nodes[ni,:3]); left=order[lo:mid]; right=order[mid:hi]; mass0=float(p[left].sum()); mass1=float(p[right].sum()); norm=mass0+mass1*math.exp(value)
                out=p.copy(); out[left]*=(mass0+mass1)/norm; out[right]*=(mass0+mass1)*math.exp(value)/norm
            else: out=p.copy()
            assert np.all(out>0) and abs(out.sum()+outside-1)<1e-12
            gamma=result_global['gate'][name]['gamma'][int(data['q'][row])]; mixed=(1-gamma)*p+gamma*out
            assert np.all(mixed>0) and abs(mixed.sum()+outside-1)<1e-12; checks+=1
    return dict(contexts=len(rows),models=9,full_joint_cases=checks,positive=True,root_Han_and_nonHan_preserved=True)
def main():
    global result_global
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(ref.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    result_global=result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8')); assert result['model_sha256']==ref.sha(HERE/'MODEL.json')
    proof=result['prerequisites']; coef=250/1251; gain=.55*math.log2(math.exp(coef)/(.5+.5*math.exp(coef)))+.45*math.log2(1/(.5+.5*math.exp(coef)))
    assert proof['status']=='PASS' and np.allclose(proof['weak_theta'],[coef,-coef],atol=1e-12,rtol=0) and abs(proof['weak_gain_bits']-gain)<1e-12
    assert all(proof[k] for k in ('NULL_no_source','nonprefix_ratio_zero','Compose4','legal_joint_positive_normalized')) and proof['selected_feature']==1
    sourceproof=result['source_prerequisites']; assert sourceproof['status']=='PASS'
    assert all(sourceproof[k] for k in ('independent_string_views','old_feature_and_candidate_prefix_exact','missing_n0_n1_n2_zero','full_state_roundtrip','long_internal_position','B37_internal_separation','actual_new_family_synthetic_source_selected','NULL_no_source','UNDIR_swap_exact'))
    data,words,meta=ref.reconstruct(); assert result['metadata']==meta; cb=ref.books()
    codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes=codec['nodes']; order=codec['order']; rank=codec['rank']; reps=codec['reps']
    independent_order=sorted(range(11172),key=lambda i:tuple(cb['TRUE'][i][-1-int(b)] for b in reps)); assert np.array_equal(order,independent_order)
    grouped=defaultdict(list)
    for di,d in enumerate(meta['documents']):
        if d['part']==0: grouped[d['author']].append(di)
    trdocs=[]; vdocs=[]
    for author,ids in sorted(grouped.items()):
        ids.sort(key=lambda i:meta['documents'][i]['id']); cut=max(1,math.floor(.8*len(ids))); trdocs+=ids[:cut]; vdocs+=ids[cut:]
    assert trdocs==result['inner_fit_doc_indices'] and vdocs==result['inner_select_doc_indices']
    tr=np.flatnonzero(np.isin(data['doc'],trdocs)); vr=np.flatnonzero(np.isin(data['doc'],vdocs)); g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ta=tr[data['q'][tr]>=0]; va=vr[data['q'][vr]>=0]; ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]; pd=np.flatnonzero(data['q'][dev]>=0)
    pool,support=independent_pool(data,ta,nodes,rank); assert pool==result['output_pool']==saved['output_pool'] and support==result['pool_support']==saved['pool_support']
    inner=reference.build(data,tr); tables=reference.build(data,g)
    for name,ts in (('TABLES_INNER.npz',inner),('TABLES_GROW.npz',tables)):
        assert result['parent_archives_sha256'][name]==ref.sha(HERE/name); arc=np.load(HERE/name,allow_pickle=False)
        for n,(counts,totals) in ts.items(): ref.verify_table(counts,arc,n)
    ip=projections(inner,nodes,pool,rank); gp=projections(tables,nodes,pool,rank)
    R=relations(data,ta,ip,nodes,pool,rank); V=relations(data,va,ip,nodes,pool,rank); RG=relations(data,ga,gp,nodes,pool,rank); RC=relations(data,ca,gp,nodes,pool,rank); RD=relations(data,da,gp,nodes,pool,rank)
    _,G,H=moment(R,np.zeros(len(ta),dtype=np.uint8)); coeff=theta(G,H)[0]; values=np.asarray([ll(coeff[j],s).sum() for j,s in enumerate(V['info'])]); j=int(np.argmax(values)); Q=max(6,len(pool)); charge=max(math.log2(Q)+math.log2(3)+math.log2(len(ta))+1,math.log2(Q)+.5*math.log2(len(ta))+1)
    root=dict(query=j if values[j]>charge else None,select_gain_bits=float(values[j]) if values[j]>charge else 0.)
    assert root['query']==saved['root_inner']['query'] and abs(root['select_gain_bits']-saved['root_inner']['select_gain_bits'])<1e-6
    assert abs(charge-saved['root_inner']['penalty_bits'])<1e-10 and np.allclose(coeff,saved['root_inner']['all_theta_inner'],atol=1e-10,rtol=0) and np.allclose(values,saved['root_inner']['all_select_gain_bits'],atol=1e-6,rtol=0)
    bc=reference.base_p(data,cal,tables); bd=reference.base_p(data,dev,tables); predictions=dict(bd); proofs={}
    for name in ('ROOT',*prior.CONFIG):
        model=saved['models'][name]; Xc=Xd=None
        if name!='ROOT':
            variant,joint=prior.CONFIG[name]; Xf,defs=prior.independent_features(data,ta,words,variant,cb); Xv,_=prior.independent_features(data,va,words,variant,cb); assert defs==saved['definitions'][name]; candidates=prior.registered(defs,variant,joint)
            assert len(candidates)==saved['scans'][name]['candidate_count']; proofs[name]=select_audit(Xf,Xv,candidates,R,V,root,model,saved['scans'][name]); del Xf,Xv
            Xg,_=prior.independent_features(data,ga,words,variant,cb); Xc,_=prior.independent_features(data,ca,words,variant,cb); Xd,_=prior.independent_features(data,da,words,variant,cb)
        j=model['query']
        if model['features'] is None:
            assert j==root['query']; _,G,H=moment(RG,np.zeros(len(ga),dtype=np.uint8)); co=float(theta(G,H)[0,j]) if j is not None else 0.; assert np.allclose(model['theta'],[co]*4,atol=1e-10,rtol=0)
        else:
            N,G,H=moment(RG,reference.code(Xg,model['features'])); co=theta(G,H)[:,j]
            assert np.array_equal(N[:,j],model['moment_N']) and np.allclose(G[:,j],model['moment_G'],atol=1e-6,rtol=0) and np.allclose(H[:,j],model['moment_H'],atol=1e-6,rtol=0) and np.allclose(co,model['theta'],atol=1e-10,rtol=0)
        cr=ratio(model,Xc,RC); dr=ratio(model,Xd,RD); q=data['q'][ca]; evidence=np.asarray([np.log2(cr[q==i]).sum() for i in range(5)]); gamma=1/(1+np.exp2(np.clip(10-evidence,-1023,1023)))
        assert np.allclose(evidence,result['gate'][name]['evidence_bits'],atol=1e-7,rtol=0) and np.allclose(gamma,result['gate'][name]['gamma'],atol=1e-9,rtol=0)
        raw=bd['RECENT'].copy(); raw[pd]*=dr; assert abs((-np.log2(raw)).mean()-result['raw_bpc'][name])<1e-10
        final=bd['RECENT'].copy(); final[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*dr; predictions[name]=final
        if name in ('TRUE_JOINT','UNDIR_JOINT'):
            Xs,_=prior.independent_features(data,da,words,variant,cb,True); swapped=bd['RECENT'].copy(); swapped[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*ratio(model,Xs,RD)
            if name=='TRUE_JOINT': predictions['SWAP']=swapped
            else: assert np.array_equal(Xs,Xd) and np.array_equal(swapped,final)
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0)); novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])]); newids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    counts=dict(grow_symbols=len(g),inner_fit_symbols=len(tr),inner_select_symbols=len(vr),inner_fit_active=len(ta),inner_select_active=len(va),dev_symbols=len(dev),dev_documents=len(set(data['doc'][dev])),dev_author_keys=2,new_word_positions=int(novel.sum()),new_word_documents=len(set(data['doc'][dev][novel])),new_word_values=len(newids),new_word_nonempty_positions=int((novel&(data['q'][dev]>0)).sum())); assert counts==result['counts']
    loss={k:-np.log2(v) for k,v in predictions.items()}; metrics={}; q=data['q'][dev]
    for k,v in loss.items():
        metrics[k]=dict(bpc=float(v.mean()),bits=float(v.sum()),active_bits_per_position=float(v[q>=0].mean()),nonempty_bits_per_position=float(v[q>0].mean()),new_word_bits_per_position=float(v[novel].mean()),new_word_nonempty_bits_per_position=float(v[novel&(q>0)].mean()))
        assert all(abs(value-result['metrics'][k][key])<1e-7 for key,value in metrics[k].items())
    names=('BASE','RECENT','PAIR','ROOT','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT'); best=min(names,key=lambda k:metrics[k]['bpc']); docs=[]
    for di in sorted(set(data['doc'][dev])):
        mask=data['doc'][dev]==di; docs.append(dict(doc_index=int(di),n=int(mask.sum()),bits={k:float(v[mask].sum()) for k,v in loss.items()}))
    for a,b in zip(docs,result['documents']):
        assert a['doc_index']==b['doc_index'] and a['n']==b['n'] and all(abs(v-b['bits'][k])<1e-7 for k,v in a['bits'].items())
    ns=np.asarray([d['n'] for d in docs]); delta=np.asarray([d['bits'][best]-d['bits']['TRUE_JOINT'] for d in docs]); rng=np.random.default_rng(3101); estimates=[]
    for _ in range(1000):
        ix=rng.integers(0,len(docs),len(docs)); estimates.append(delta[ix].sum()/ns[ix].sum())
    ci=dict(lower=float(np.quantile(estimates,.025)),upper=float(np.quantile(estimates,.975)),positive_documents=int((delta>0).sum()),negative_documents=int((delta<0).sum()),comparator=best); assert ci['comparator']==result['document_ci']['comparator'] and all(abs(ci[k]-result['document_ci'][k])<1e-9 for k in ('lower','upper','positive_documents','negative_documents'))
    gains={k:metrics[k]['bpc']-metrics['TRUE_JOINT']['bpc'] for k in (*names,'TRUE_SINGLE','SHUFFLE_JOINT','TOKEN_JOINT','JAMO_JOINT','SWAP')}; layers={k:metrics['CURRENT_JOINT'][k]-metrics['TRUE_JOINT'][k] for k in ('nonempty_bits_per_position','new_word_bits_per_position')}; passed=gains[best]>=.002 and ci['lower']>0 and gains['TRUE_SINGLE']>=.002 and all(v>=.005 for v in layers.values()) and all(gains[k]>=.002 for k in ('SHUFFLE_JOINT','TOKEN_JOINT','SWAP')); signal=saved['models']['TRUE_JOINT']['features'] is not None and any(gains[k]>0 for k in ('CURRENT_JOINT','ROOT','RECENT')); input_pass=counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and counts['new_word_documents']>=8 and len(newids)>=20 and counts['new_word_nonempty_positions']>=200
    status='INCONCLUSIVE_INPUT_SAMPLE' if not input_pass else 'RELATION_RESIDUAL_SIGNAL_EXPLORATORY' if passed else 'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE'; assert status==result['status'] and passed==result['quality_gates']['all_gates_pass'] and bool(input_pass)==result['input_pass']
    for label,ts in (('inner',inner),('grow',tables)):
        expected={n:16*sum(0xac00<=y<=0xd7a3 for (a,y) in ts[n][0])+8 for n in NAMES}; assert expected==result['costs'][label+'_index_bytes']
        expectedbase=sum(16*(len(c)+len(t)) for c,t in ts.values()); assert expectedbase==result['costs']['parent_'+label+'_arrays']
    for label,rs in (('GROW',ga),('DEV',da)):
        positions={}
        for role in ('a','b'):
            values=list(map(int,data[role][rs])); unique=set(values); grouped=defaultdict(list)
            for wi in unique:
                w=words[wi]; grouped[(w[:1],w[-1:],tuple(len(w)<=t for t in (1,2,3,4)))].append(wi)
            split=[ids for ids in grouped.values() if len({words[i][-2] if len(words[i])>=3 else None for i in ids})>1]; affected=set(i for ids in split for i in ids)
            positions[role]=dict(active_positions=len(rs),valid_inner_positions=sum(len(words[i])>=3 for i in values),valid_inner_word_values=sum(len(words[i])>=3 for i in unique),endpoint_groups=len(grouped),endpoint_collision_groups=sum(len(ids)>1 for ids in grouped.values()),groups_split_by_inner_glyph=len(split),word_values_in_split_groups=len(affected),positions_in_split_groups=sum(i in affected for i in values))
        assert positions==result['source_positions'][label]
    assert result['costs']['source_inner_cache_array_bytes_all_books']==len(words)*(58+58+58+68)
    assert result['costs']['source_endpoint_cache_array_bytes_all_books']==2*len(words)*(58+58+58+68)
    expected_payload={n:sum(4+(len(w)*(68 if n=='JAMO' else 58)+7)//8 for w in words) for n in cb}
    assert expected_payload==result['costs']['source_state_payload_bytes_all_books']
    norm=normalization(data,[int(ca[0]),int(ca[-1]),int(da[0]),int(da[-1])],tables,pool,nodes,order,saved,words,cb)
    report=dict(status='PASS',original_Counter_parents=True,legal_pool_all_support_checked=True,all_candidate_Fork_moments=proofs,refit_and_CAL_DEV_metrics_CI_gates=True,normalization=norm,UNDIR_swap_exact=True,cost_indices_included=True,result_sha256=ref.sha(HERE/'RESULT.json'))
    (HERE/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8'); print(json.dumps(report))
if __name__=='__main__': main()
