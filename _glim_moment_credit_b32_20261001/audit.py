"""Independent continuous credit moments, source ranking and full-probability audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('b31_counter_reference',ROOT/'_glim_normalized_residual_b31_20261001/audit.py')
reference=importlib.util.module_from_spec(spec); spec.loader.exec_module(reference)
prior=reference.prior; ref=reference.ref


def moments(b,t,groups):
    N=np.bincount(groups,minlength=4); G=np.zeros((4,6)); H=np.zeros((4,6))
    for j in range(6):
        observed=np.bincount(groups,weights=t[:,j],minlength=4)
        predicted=np.bincount(groups,weights=b[:,j],minlength=4)
        squared=np.bincount(groups,weights=b[:,j]**2,minlength=4)
        G[:,j]=observed-predicted
        H[:,j]=predicted-squared
    assert H.min()>-1e-8
    return N,G,H


def theta(G,H): return np.minimum(1.,np.maximum(-1.,G/(H+1)))


def cost(children,M,N):
    old=(children-1)*math.log2(M*6)+children*math.log2(3)+math.log2(N)+1
    new=(children-1)*math.log2(M*6)+children*.5*math.log2(N)+1
    return max(old,new)


def log_gain(coef,b,t):
    multiplier=np.exp(coef)
    return np.log2(np.where(t,multiplier,1.)/((1-b)+b*multiplier))


def audit_selection(Xf,Xv,candidates,b,t,bv,tv,root,model,scan):
    rank_tuples=[]; moments_by_candidate={}
    for ci,fs in enumerate(candidates):
        group=reference.code(Xf,fs); N,G,H=moments(b,t,group); observed=np.flatnonzero(N)
        if len(observed)<2 or N[observed].min()<512:
            assert scan['all_ranks'][ci] is None; continue
        coef=theta(G,H); charge=cost(len(observed),len(candidates),len(Xf))
        Q=(G*coef-.5*(H+1)*coef**2).sum(axis=0)/math.log(2)-charge
        assert np.allclose(Q,scan['all_ranks'][ci],atol=1e-6,rtol=0)
        moments_by_candidate[ci]=(N,G,H,coef,charge)
        # Recorded ranks are independently checked; use their IEEE values for the specified stable tie order.
        rank_tuples.extend((scan['all_ranks'][ci][j],ci,j) for j in range(6))
    assert len(moments_by_candidate)==scan['eligible_candidates']
    rank_tuples.sort(key=lambda a:(-a[0],a[1],a[2])); shortlist=sorted(rank_tuples[:24],key=lambda a:(a[1],a[2]))
    assert len(shortlist)==len(scan['shortlist']) and scan['shortlist_limit']==24
    best=0.; winner=None
    for (_,ci,j),saved in zip(shortlist,scan['shortlist']):
        assert saved['candidate_index']==ci and saved['query']==j
        N,G,H,coeff,charge=moments_by_candidate[ci]; coef=coeff[:,j]
        assert np.allclose(coef,saved['theta_inner'],atol=1e-10,rtol=0)
        group=reference.code(Xv,candidates[ci]); gain=float(log_gain(coef[group],bv[:,j],tv[:,j]).sum())
        score=gain-root['select_gain_bits']-charge
        assert abs(gain-saved['select_gain_bits'])<1e-6 and abs(score-saved['score_bits'])<1e-6 and abs(charge-saved['penalty_bits'])<1e-10
        if score>best+1e-9: best=score; winner=(ci,j)
    if model['features'] is None: assert winner is None
    else:
        ci,j=model['candidate_index'],model['query']; chosen=next(s for s in scan['shortlist'] if (s['candidate_index'],s['query'])==(ci,j))
        assert chosen['score_bits']>=best-1e-6 and tuple(model['features'])==tuple(candidates[ci]) and chosen['score_bits']>0
    return dict(all_candidate_moments_checked=len(candidates),eligible_candidates=len(moments_by_candidate),shortlist_exact_predictions_checked=len(shortlist),source_selected=model['features'] is not None,best_score_bits=best)


def ratio(model,X,b,t):
    if model['query'] is None: return np.ones(len(b))
    group=np.zeros(len(b),dtype=np.uint8) if model['features'] is None else reference.code(X,model['features'])
    factor=np.exp(np.asarray(model['theta'])[group]); j=model['query']
    return np.where(t[:,j],factor,1)/((1-b[:,j])+factor*b[:,j])


def primitives(saved):
    expected_theta=500/2501
    expected=.55*math.log2(math.exp(expected_theta)/(.5+.5*math.exp(expected_theta)))+.45*math.log2(1/(.5+.5*math.exp(expected_theta)))
    assert abs(saved['weak_theta']-expected_theta)<1e-12 and abs(saved['weak_gain_bits']-expected)<1e-12 and expected>0
    assert saved['residual_selected_feature']==1 and saved['residual_score_bits']>0
    assert all(saved[k] for k in ('NULL_no_source_split','zero_error_zero_theta','fixed_parent_moment_compose','normalized_positive','same_group_odds_preserved'))
    # Independent strong fixture moment calculation, including the source-free comparator.
    rows=[(x,z,e,n) for x in (0,1) for z in (0,1) for e,n in ((0,1800),(1,200))]
    allG=sum(n*((e*z)-(.5 if e else .001)) for x,z,e,n in rows)
    allH=sum(n*(.5 if e else .001)*(1-(.5 if e else .001)) for x,z,e,n in rows)
    global_theta=max(-1,min(1,allG/(allH+1)))
    global_gain=sum(n*math.log2((math.exp(global_theta) if e*z else 1)/((1-(.5 if e else .001))+(.5 if e else .001)*math.exp(global_theta))) for x,z,e,n in rows)
    root_cost=math.log2(6)+math.log2(3)+math.log2(8000)+1
    root_gain=global_gain if global_gain>root_cost else 0.
    source_gain=0.
    for zvalue in (0,1):
        part=[r for r in rows if r[1]==zvalue]
        G=sum(n*((e*z)-(.5 if e else .001)) for x,z,e,n in part)
        H=sum(n*(.5 if e else .001)*(1-(.5 if e else .001)) for x,z,e,n in part)
        coefficient=max(-1,min(1,G/(H+1))); assert coefficient==(-1 if zvalue==0 else 1)
        source_gain+=sum(n*math.log2((math.exp(coefficient) if e*z else 1)/((1-(.5 if e else .001))+(.5 if e else .001)*math.exp(coefficient))) for x,z,e,n in part)
    expected_score=source_gain-root_gain-cost(2,2,8000)
    assert abs(expected_score-saved['residual_score_bits'])<1e-7
    return 'PASS_ANALYTIC_WEAK_AND_STRONG'


def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(ref.sha(Path(i['path']))==i['sha256'] for i in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    assert result['model_sha256']==ref.sha(HERE/'MODEL.json'); primitive=primitives(result['prerequisites'])
    data,words,meta=ref.reconstruct(); reference.words_global=words; assert result['metadata']==meta
    cb=ref.books(); bits=[next(i for i in range(lo,hi) if len({glyph[-1-i] for glyph in cb['TRUE']})==2) for lo,hi in ((0,18),(18,23),(23,33),(33,37),(37,53),(53,58))]
    assert bits==saved['output_bits']==result['output_bits']
    grouped=defaultdict(list)
    for di,d in enumerate(meta['documents']):
        if d['part']==0: grouped[d['author']].append(di)
    train_docs=[]; select_docs=[]
    for author,ids in sorted(grouped.items()):
        ids.sort(key=lambda i:meta['documents'][i]['id']); cut=max(1,math.floor(.8*len(ids)))
        train_docs+=ids[:cut]; select_docs+=ids[cut:]
    assert train_docs==result['inner_fit_doc_indices'] and select_docs==result['inner_select_doc_indices']
    tr=np.flatnonzero(np.isin(data['doc'],train_docs)); va=np.flatnonzero(np.isin(data['doc'],select_docs))
    g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ta=tr[data['q'][tr]>=0]; vra=va[data['q'][va]>=0]; ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]
    pc=np.flatnonzero(data['q'][cal]>=0); pd=np.flatnonzero(data['q'][dev]>=0)
    inner=reference.build(data,tr); tables=reference.build(data,g)
    bf,tf,_=reference.relation(data,ta,words,cb,bits,inner); bv,tv,_=reference.relation(data,vra,words,cb,bits,inner)
    bg,tg,_=reference.relation(data,ga,words,cb,bits,tables); bc,tc,_=reference.relation(data,ca,words,cb,bits,tables); bd,td,_=reference.relation(data,da,words,cb,bits,tables)
    _,G,H=moments(bf,tf,np.zeros(len(bf),dtype=np.uint8)); rt=theta(G,H)[0]; rv=log_gain(rt,bv,tv).sum(axis=0)
    charge=max(math.log2(6)+math.log2(3)+math.log2(len(bf))+1,math.log2(6)+.5*math.log2(len(bf))+1); j=int(np.argmax(rv)); take=rv[j]>charge
    root=dict(query=j if take else None,theta_inner=float(rt[j]) if take else 0.,select_gain_bits=float(rv[j]) if take else 0.,penalty_bits=charge)
    assert root['query']==saved['root_inner']['query'] and abs(root['select_gain_bits']-saved['root_inner']['select_gain_bits'])<1e-6
    assert np.allclose(rt,saved['root_inner']['all_theta_inner'],atol=1e-10,rtol=0) and np.allclose(rv,saved['root_inner']['all_select_gain_bits'],atol=1e-6,rtol=0)
    bcal=reference.base_p(data,cal,tables); bdev=reference.base_p(data,dev,tables); predictions=dict(bdev); proofs={}
    for name in ('ROOT',*prior.CONFIG):
        model=saved['models'][name]
        if name=='ROOT': Xc=Xd=None
        else:
            variant,joint=prior.CONFIG[name]
            Xf,defs=prior.independent_features(data,ta,words,variant,cb); Xv,_=prior.independent_features(data,vra,words,variant,cb)
            assert defs==saved['definitions'][name]; candidates=prior.registered(defs,variant,joint); assert len(candidates)==saved['scans'][name]['candidate_count']
            proofs[name]=audit_selection(Xf,Xv,candidates,bf,tf,bv,tv,root,model,saved['scans'][name]); del Xf,Xv
            Xg,_=prior.independent_features(data,ga,words,variant,cb)
            if model['features'] is not None:
                code=reference.code(Xg,model['features']); N,G,H=moments(bg,tg,code); j=model['query']; coeff=theta(G,H)[:,j]
                assert np.array_equal(N,model['moment_N']) and np.allclose(G[:,j],model['moment_G'],atol=1e-6,rtol=0) and np.allclose(H[:,j],model['moment_H'],atol=1e-6,rtol=0)
                assert np.allclose(coeff,model['theta'],atol=1e-10,rtol=0)
                middle=len(bg)//2; chunks=[moments(bg[:middle],tg[:middle],code[:middle]),moments(bg[middle:],tg[middle:],code[middle:])]
                assert all(np.allclose(a,x+y,atol=1e-6,rtol=0) for a,x,y in zip((N,G,H),*chunks))
            del Xg
            Xc,_=prior.independent_features(data,ca,words,variant,cb); Xd,_=prior.independent_features(data,da,words,variant,cb)
        if model['features'] is None:
            query=root['query']; _,G,H=moments(bg,tg,np.zeros(len(bg),dtype=np.uint8)); coeff=float(theta(G,H)[0,query]) if query is not None else 0.
            assert model['query']==query and np.allclose(model['theta'],[coeff]*4,atol=1e-10,rtol=0)
        assert all(-1<=v<=1 for v in model['theta'])
        cr=ratio(model,Xc,bc,tc); dr=ratio(model,Xd,bd,td); q=data['q'][ca]
        evidence=np.asarray([np.log2(cr[q==i]).sum() for i in range(5)]); gamma=1/(1+np.exp2(np.clip(10-evidence,-1023,1023)))
        assert np.allclose(evidence,result['gate'][name]['evidence_bits'],atol=1e-7,rtol=0) and np.allclose(gamma,result['gate'][name]['gamma'],atol=1e-9,rtol=0)
        raw=bdev['RECENT'].copy(); raw[pd]*=dr; assert abs((-np.log2(raw)).mean()-result['raw_bpc'][name])<1e-10
        final=bdev['RECENT'].copy(); final[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*dr; predictions[name]=final
        if name=='TRUE_JOINT':
            Xs,_=prior.independent_features(data,da,words,variant,cb,True); sb,st,_=reference.relation(data,da,words,cb,bits,tables,True)
            swapped=bdev['RECENT'].copy(); swapped[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*ratio(model,Xs,sb,st); predictions['SWAP']=swapped
        elif name=='UNDIR_JOINT':
            Xs,_=prior.independent_features(data,da,words,variant,cb,True); assert np.array_equal(Xs,Xd)
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])]); newids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    expected_counts=dict(grow_symbols=len(g),inner_fit_symbols=len(tr),inner_select_symbols=len(va),inner_fit_active=len(ta),inner_select_active=len(vra),dev_symbols=len(dev),dev_documents=len(set(data['doc'][dev])),dev_author_keys=2,new_word_positions=int(novel.sum()),new_word_documents=len(set(data['doc'][dev][novel])),new_word_values=len(newids),new_word_nonempty_positions=int((novel&(data['q'][dev]>0)).sum()))
    assert result['counts']==expected_counts
    losses={k:-np.log2(p) for k,p in predictions.items()}; metrics={}
    for name,v in losses.items():
        q=data['q'][dev]; metrics[name]=dict(bpc=float(v.mean()),bits=float(v.sum()),active_bits_per_position=float(v[q>=0].mean()),nonempty_bits_per_position=float(v[q>0].mean()),new_word_bits_per_position=float(v[novel].mean()),new_word_nonempty_bits_per_position=float(v[novel&(q>0)].mean()))
        assert all(abs(value-result['metrics'][name][key])<1e-7 for key,value in metrics[name].items())
    names=('BASE','RECENT','PAIR','ROOT','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT'); best=min(names,key=lambda k:metrics[k]['bpc'])
    docs=[]
    for di in sorted(set(data['doc'][dev])):
        mask=data['doc'][dev]==di; docs.append(dict(doc_index=int(di),n=int(mask.sum()),bits={k:float(v[mask].sum()) for k,v in losses.items()}))
    for actual,expected in zip(docs,result['documents']):
        assert actual['doc_index']==expected['doc_index'] and actual['n']==expected['n'] and all(abs(v-expected['bits'][k])<1e-7 for k,v in actual['bits'].items())
    ns=np.asarray([d['n'] for d in docs]); delta=np.asarray([d['bits'][best]-d['bits']['TRUE_JOINT'] for d in docs]); rng=np.random.default_rng(3101); samples=[]
    for _ in range(1000):
        ix=rng.integers(0,len(docs),len(docs)); samples.append(delta[ix].sum()/ns[ix].sum())
    ci=dict(lower=float(np.quantile(samples,.025)),upper=float(np.quantile(samples,.975)),positive_documents=int((delta>0).sum()),negative_documents=int((delta<0).sum()),comparator=best)
    assert ci['comparator']==result['document_ci']['comparator'] and all(abs(ci[k]-result['document_ci'][k])<1e-9 for k in ('lower','upper','positive_documents','negative_documents'))
    gains={k:metrics[k]['bpc']-metrics['TRUE_JOINT']['bpc'] for k in (*names,'TRUE_SINGLE','SHUFFLE_JOINT','TOKEN_JOINT','JAMO_JOINT','SWAP')}; layers={k:metrics['CURRENT_JOINT'][k]-metrics['TRUE_JOINT'][k] for k in ('nonempty_bits_per_position','new_word_bits_per_position')}
    passed=gains[best]>=.002 and ci['lower']>0 and gains['TRUE_SINGLE']>=.002 and all(v>=.005 for v in layers.values()) and all(gains[k]>=.002 for k in ('SHUFFLE_JOINT','TOKEN_JOINT','SWAP'))
    signal=saved['models']['TRUE_JOINT']['features'] is not None and any(gains[k]>0 for k in ('CURRENT_JOINT','ROOT','RECENT'))
    input_pass=expected_counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and expected_counts['new_word_documents']>=8 and len(newids)>=20 and expected_counts['new_word_nonempty_positions']>=200
    status='INCONCLUSIVE_INPUT_SAMPLE' if not input_pass else 'RELATION_RESIDUAL_SIGNAL_EXPLORATORY' if passed else 'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE'
    assert status==result['status'] and passed==result['quality_gates']['all_gates_pass'] and input_pass==result['input_pass']
    reference.GRID=tuple(sorted({-1.,0.,1.}|{v for model in saved['models'].values() for v in model['theta']}))
    norm=reference.normalization(data,[int(ca[0]),int(ca[-1]),int(da[0]),int(da[-1])],tables,cb,bits); norm['theta_values']=len(reference.GRID)
    report=dict(status='PASS',primitive_weak_NULL_and_strong=primitive,all_registered_moments_and_shortlists=proofs,original_probabilities_Counter_projection='PASS',continuous_theta_and_fixed_parent_compose='PASS',CAL_DEV_metrics_CI_verdict='PASS',normalization=norm,UNDIR_input_swap_exact=True,output_reference_B_is_directional=True,result_sha256=ref.sha(HERE/'RESULT.json'))
    (HERE/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8'); print(json.dumps(report))


if __name__=='__main__': main()
