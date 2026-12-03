"""B32 continuous moment credit with a fixed-parent normalized read."""
import json, math
from pathlib import Path
import core
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; old=core.old


def inner_split(data,meta):
    by={}
    for di,d in enumerate(meta['documents']):
        if d['part']==0: by.setdefault(d['author'],[]).append(di)
    train=[]; select=[]
    for author,items in sorted(by.items()):
        items.sort(key=lambda i:meta['documents'][i]['id']); cut=max(1,int(.8*len(items)))
        train.extend(items[:cut]); select.extend(items[cut:])
    assert not set(train)&set(select)
    return np.flatnonzero(np.isin(data['doc'],train)),np.flatnonzero(np.isin(data['doc'],select)),train,select


def decide(metrics,ci,models,input_pass):
    names=('BASE','RECENT','PAIR','ROOT','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT')
    best=min(names,key=lambda k:metrics[k]['bpc'])
    gains={k:metrics[k]['bpc']-metrics['TRUE_JOINT']['bpc'] for k in (*names,'TRUE_SINGLE','SHUFFLE_JOINT','TOKEN_JOINT','JAMO_JOINT','SWAP')}
    layers={k:metrics['CURRENT_JOINT'][k]-metrics['TRUE_JOINT'][k] for k in ('nonempty_bits_per_position','new_word_bits_per_position')}
    passed=gains[best]>=.002 and ci['lower']>0 and gains['TRUE_SINGLE']>=.002 and all(v>=.005 for v in layers.values()) and all(gains[k]>=.002 for k in ('SHUFFLE_JOINT','TOKEN_JOINT','SWAP'))
    signal=models['TRUE_JOINT']['features'] is not None and any(gains[k]>0 for k in ('CURRENT_JOINT','ROOT','RECENT'))
    return ('INCONCLUSIVE_INPUT_SAMPLE' if not input_pass else 'RELATION_RESIDUAL_SIGNAL_EXPLORATORY' if passed else 'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE'),dict(best_comparator=best,gains=gains,layer_gains=layers,all_gates_pass=passed)


def prerequisites():
    bweak=np.full((10000,6),.5); labels=(np.arange(10000)%100<55).astype(float)
    tweek=np.tile(labels[:,None],(1,6)); N,G,H=core.moments(bweak,tweek,np.zeros(10000,dtype=np.uint8))
    theta=float(core.learned(G,H)[0,0]); gain=float(core.gains(theta,bweak[:,0],tweek[:,0]).mean())
    assert 0<theta<1 and gain>0 and abs(theta-500/2501)<1e-12
    x=[]; zz=[]; ee=[]
    for a in range(2):
        for c in range(2):
            for flag,count in ((0,1800),(1,200)):
                x.extend([a]*count); zz.extend([c]*count); ee.extend([flag]*count)
    X=np.column_stack((x,zz)).astype(np.uint8); e=np.asarray(ee); z=np.asarray(zz)
    b=np.tile(np.where(e,.5,.001)[:,None],(1,6)); t=np.tile((e*z)[:,None],(1,6))
    root=core.root_choice(b,t,b,t); selected,scan=core.select(X,X,[(0,),(1,)],b,t,b,t,root)
    assert selected['features']==[1] and selected['score_bits']>0
    fitted=core.refit(selected,X,b,t,root); assert fitted['theta'][:2]==[-1.,1.]
    codes=core.encoded(X,(1,)); full=core.moments(b,t,codes); left=core.moments(b[:4000],t[:4000],codes[:4000]); right=core.moments(b[4000:],t[4000:],codes[4000:])
    assert all(np.allclose(a,l+r,atol=1e-8,rtol=0) for a,l,r in zip(full,left,right))
    ix=np.arange(10000); NX=np.column_stack(((ix//2)%2,(ix//4)%2)).astype(np.uint8)
    nb=np.full((10000,6),.5); nt=np.tile((ix%2)[:,None],(1,6)); nr=core.root_choice(nb,nt,nb,nt)
    ns,_=core.select(NX,NX,[(0,),(1,)],nb,nt,nb,nt,nr)
    assert ns is None and nr['query'] is None
    assert np.array_equal(core.learned(*core.moments(nb,nt,np.zeros(10000,dtype=np.uint8))[1:]),np.zeros((4,6)))
    for coefficient in (-1.,0.,theta,1.):
        p=np.asarray([.2,.3,.5]); g=np.asarray([1,0,0]); q=p*np.exp(coefficient*g)/(1+.2*np.expm1(coefficient))
        assert abs(q.sum()-1)<1e-14 and np.all(q>0) and abs(q[1]/q[2]-.6)<1e-14
    return dict(status='PASS',weak_theta=theta,weak_gain_bits=gain,residual_selected_feature=1,residual_score_bits=selected['score_bits'],NULL_no_source_split=True,zero_error_zero_theta=True,fixed_parent_moment_compose=True,normalized_positive=True,same_group_odds_preserved=True)


def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    assert all(old.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    proof=prerequisites()
    data,words,meta=old.dataset(); books=old.codebooks(); book=books['TRUE']; bits=core.output_queries(book)
    train,val,train_docs,val_docs=inner_split(data,meta)
    g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ta=train[data['q'][train]>=0]; va=val[data['q'][val]>=0]; ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]
    pc=np.flatnonzero(data['q'][cal]>=0); pd=np.flatnonzero(data['q'][dev]>=0)
    it=old.base_model(data,train); tables=old.base_model(data,g)
    bt,tt=core.relation_arrays(data,ta,words,book,bits,it); bv,tv=core.relation_arrays(data,va,words,book,bits,it)
    del it
    bg,tg=core.relation_arrays(data,ga,words,book,bits,tables)
    bc,tc=core.relation_arrays(data,ca,words,book,bits,tables); bd,td=core.relation_arrays(data,da,words,book,bits,tables)
    bpc=old.base_predictions(data,cal,tables); bpd=old.base_predictions(data,dev,tables)
    previous=json.loads((ROOT/'_glim_bit_mask_tree_b26_20261001/RESULT.json').read_text(encoding='utf8'))
    assert previous['metadata']==meta
    for name in ('BASE','RECENT','PAIR'): assert abs((-np.log2(bpd[name])).mean()-previous['metrics'][name]['bpc'])<1e-12
    features=core.program.Features(words,books); root=core.root_choice(bt,tt,bv,tv)
    root_model=core.refit(None,None,bg,tg,root)
    models={'ROOT':root_model}; scans={}; definitions={}; gates={}; metrics_raw={}; predictions=dict(bpd)

    def evaluate(name,model,Xc,Xd,swap=False):
        cr=core.log_ratio(model,Xc,bc,tc); dr=core.log_ratio(model,Xd,bd,td)
        raw=bpd['RECENT'].copy(); raw[pd]*=np.exp(dr); metrics_raw[name]=float((-np.log2(raw)).mean())
        cq=data['q'][ca]; evidence=[float((cr[cq==q]/math.log(2)).sum()) for q in range(5)]
        gamma=old.gamma_from_evidence(evidence); gates[name]={'evidence_bits':evidence,'gamma':gamma.tolist()}
        full=bpd['RECENT'].copy(); full[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*np.exp(dr); predictions[name]=full
        return full,gamma

    evaluate('ROOT',root_model,None,None)
    for name,(variant,joint) in core.program.MODELS.items():
        Xf,defs=features.get(data,ta,variant); Xv,_=features.get(data,va,variant)
        candidates=core.program.family(defs,variant,joint)
        selected,scan=core.select(Xf,Xv,candidates,bt,tt,bv,tv,root); del Xf,Xv
        Xg,_=features.get(data,ga,variant); model=core.refit(selected,Xg,bg,tg,root); del Xg
        models[name]=model; definitions[name]=defs; scans[name]=scan
        Xc,_=features.get(data,ca,variant); Xd,_=features.get(data,da,variant)
        full,gamma=evaluate(name,model,Xc,Xd); del Xc,Xd
        if name in ('TRUE_JOINT','UNDIR_JOINT'):
            Xs,_=features.get(data,da,variant,True)
            # Output relation reference changes with the same source exchange.
            # Preserve original RECENT parent; recompute group projection with original addresses.
            masses=core.parent_masses(data,da,tables,book,bits)
            last=np.asarray([[((book[ord(w[-1])-0xac00]>>i)&1) if w else 0 for i in bits] for w in words])
            ref=last[data['a'][da]]; sb=np.where(ref,masses[:,0,None]-masses[:,1:],masses[:,1:])
            target=core.group_flags(data['y'][da],book,bits); st=target[:,0,None]*(target[:,1:]!=ref)
            sr=core.log_ratio(model,Xs,sb,st)
            swapped=bpd['RECENT'].copy(); swapped[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*np.exp(sr)
            if name=='TRUE_JOINT': predictions['SWAP']=swapped
            # UNDIR input predicate is symmetric; its B-referenced output query is not.
            else:
                Xoriginal,_=features.get(data,da,variant)
                assert np.array_equal(Xs,Xoriginal)
            del Xs,sb,st
    for p in predictions.values(): assert np.all((p>0)&(p<=1)&np.isfinite(p))
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])]); newids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    counts=dict(grow_symbols=len(g),inner_fit_symbols=len(train),inner_select_symbols=len(val),inner_fit_active=len(ta),inner_select_active=len(va),dev_symbols=len(dev),dev_documents=len(set(data['doc'][dev])),dev_author_keys=2,new_word_positions=int(novel.sum()),new_word_documents=len(set(data['doc'][dev][novel])),new_word_values=len(newids),new_word_nonempty_positions=int((novel&(data['q'][dev]>0)).sum()))
    input_pass=counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and counts['new_word_documents']>=8 and len(newids)>=20 and counts['new_word_nonempty_positions']>=200
    losses={k:-np.log2(p) for k,p in predictions.items()}; metrics=old.summarize(losses,data,dev,novel)
    best=min(('BASE','RECENT','PAIR','ROOT','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT'),key=lambda k:metrics[k]['bpc'])
    docs=[]
    for di in sorted(set(data['doc'][dev])):
        mask=data['doc'][dev]==di; docs.append(dict(doc_index=int(di),n=int(mask.sum()),bits={k:float(v[mask].sum()) for k,v in losses.items()}))
    ns=np.asarray([d['n'] for d in docs]); delta=np.asarray([d['bits'][best]-d['bits']['TRUE_JOINT'] for d in docs]); ix=np.random.default_rng(3101).integers(0,len(docs),(1000,len(docs)))
    est=delta[ix].sum(axis=1)/ns[ix].sum(axis=1); ci=dict(lower=float(np.quantile(est,.025)),upper=float(np.quantile(est,.975)),positive_documents=int((delta>0).sum()),negative_documents=int((delta<0).sum()),comparator=best)
    status,gates_quality=decide(metrics,ci,models,bool(input_pass))
    (HERE/'MODEL.json').write_text(json.dumps(dict(models=models,definitions=definitions,scans=scans,output_bits=bits,root_inner=root),indent=2),encoding='utf8')
    result=dict(status=status,prerequisites=proof,metrics=metrics,raw_bpc=metrics_raw,gate=gates,quality_gates=gates_quality,document_ci=ci,documents=docs,counts=counts,inner_fit_doc_indices=train_docs,inner_select_doc_indices=val_docs,input_pass=bool(input_pass),output_bits=bits,model_sha256=old.sha(HERE/'MODEL.json'),metadata=meta,original_baselines_reproduced=True,selected={k:dict(features=v['features'],query=v['query'],theta=v['theta']) for k,v in models.items()},correction_parameter_bound=4,claim_boundary='Common canonical output relation in all models; input structure comparison only; exposed exploratory DEV.')
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ('status','counts','metrics','quality_gates','selected')}))


if __name__=='__main__': main()
