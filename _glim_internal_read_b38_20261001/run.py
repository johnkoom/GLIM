"""B38 internal source codeword legal-Fork conditional residual learning on a fixed RECENT parent."""
import json, math
from pathlib import Path
import core
import preflight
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
    ix=np.arange(11000); z=(ix>=5000).astype(np.uint8); z[10000:]=ix[10000:]%2
    X=np.column_stack((ix%2,z)).astype(np.uint8); rows=np.arange(10000)
    b=np.full(10000,.5); t=(rows%100<np.where(z[:10000]==0,55,45)).astype(float)
    R=dict(n=11000,info=[dict(rows=rows,b=b,t=t,residual=t-b,variance=b*(1-b))])
    root=core.root_choice(R,R); selected,scan=core.select(X,X,[(0,),(1,)],R,R,root)
    assert root['query'] is None and selected['features']==[1] and selected['score_bits']>0
    model=core.refit(selected,X,R,root); assert abs(model['theta'][0]-250/1251)<1e-12 and abs(model['theta'][1]+250/1251)<1e-12
    ratio=core.log_ratio(model,X,R); assert np.array_equal(ratio[10000:],np.zeros(1000))
    gain=float(ratio[:10000].mean()/math.log(2)); assert gain>0
    NX=np.column_stack(((ix//2)%2,(ix//4)%2)).astype(np.uint8); nt=(rows%2).astype(float)
    NR=dict(n=11000,info=[dict(rows=rows,b=b,t=nt,residual=nt-b,variance=b*(1-b))])
    nr=core.root_choice(NR,NR); ns,_=core.select(NX,NX,[(0,),(1,)],NR,NR,nr); assert ns is None and nr['query'] is None
    code=core.encoded(X,[1]); full=core.moments(R,code)
    chunks=[]
    for lo,hi in ((0,2750),(2750,5500),(5500,8250),(8250,11000)):
        keep=(rows>=lo)&(rows<hi); r=dict(n=hi-lo,info=[dict(rows=rows[keep]-lo,b=b[keep],t=t[keep],residual=(t-b)[keep],variance=(b*(1-b))[keep])]); chunks.append(core.moments(r,code[lo:hi]))
    assert all(np.allclose(a,sum(s[k] for s in chunks),atol=1e-8,rtol=0) for k,a in enumerate(full))
    codec=core.codec_load(); parent=np.full(11172,.02/11170); parent[0]=parent[112]=.49; witness=codec.fork_between(0,112); assert witness==2638
    for theta in (-1.,0.,model['theta'][0],1.):
        q,_,_=codec.read(parent,{witness:theta}); assert np.all(q>0) and abs(q.sum()-1)<1e-12
        if theta==0: assert np.max(np.abs(q/parent-1))<1e-10
    return dict(status='PASS',weak_theta=model['theta'][:2],weak_gain_bits=gain,selected_feature=1,NULL_no_source=True,nonprefix_ratio_zero=True,Compose4=True,legal_joint_positive_normalized=True)


def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    assert all(old.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    source_proof=preflight.check(core); proof=prerequisites(); codec=core.codec_load()
    data,words,meta=old.dataset(); books=old.codebooks()
    train,val,train_docs,val_docs=inner_split(data,meta)
    g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ta=train[data['q'][train]>=0]; va=val[data['q'][val]>=0]; ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]
    pc=np.flatnonzero(data['q'][cal]>=0); pd=np.flatnonzero(data['q'][dev]>=0)
    pool,pool_support=core.pool_for(data,ta,codec)
    if not pool:
        (HERE/'RESULT.json').write_text(json.dumps(dict(status='INPUT_SUPPORT_INSUFFICIENT',pool_support=pool_support,prerequisites=proof)),encoding='utf8'); return
    it=old.base_model(data,train); tables=old.base_model(data,g)
    def save_tables(ts,name):
        arrays={}
        for k,t in ts.items(): t.save(arrays,k)
        np.savez(HERE/name,**arrays)
    save_tables(it,'TABLES_INNER.npz'); save_tables(tables,'TABLES_GROW.npz')
    ip=core.PrefixParent(it,codec); gp=core.PrefixParent(tables,codec)
    costs=dict(inner_index_bytes={n:x.logical_bytes() for n,x in ip.index.items()},grow_index_bytes={n:x.logical_bytes() for n,x in gp.index.items()},
        parent_inner_arrays=sum(getattr(t,k).nbytes for t in it.values() for k in ('address','total','key','count')),parent_grow_arrays=sum(getattr(t,k).nbytes for t in tables.values() for k in ('address','total','key','count')),
        codec_archive_bytes=(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz').stat().st_size)
    rt=core.relations(data,ta,ip,pool); rv=core.relations(data,va,ip,pool); del ip,it
    rg=core.relations(data,ga,gp,pool); rc=core.relations(data,ca,gp,pool); rd=core.relations(data,da,gp,pool)
    costs['relation_arrays_bytes']=sum(sum(v.nbytes for s in R['info'] for v in s.values()) for R in (rt,rv,rg,rc,rd))
    del gp
    bpc=old.base_predictions(data,cal,tables); bpd=old.base_predictions(data,dev,tables)
    previous=json.loads((ROOT/'_glim_bit_mask_tree_b26_20261001/RESULT.json').read_text(encoding='utf8'))
    assert previous['metadata']==meta
    for name in ('BASE','RECENT','PAIR'): assert abs((-np.log2(bpd[name])).mean()-previous['metrics'][name]['bpc'])<1e-12
    features=core.program.Features(words,books); root=core.root_choice(rt,rv)
    root_model=core.refit(None,None,rg,root)
    models={'ROOT':root_model}; scans={}; definitions={}; gates={}; metrics_raw={}; predictions=dict(bpd)

    def evaluate(name,model,Xc,Xd,swap=False):
        cr=core.log_ratio(model,Xc,rc); dr=core.log_ratio(model,Xd,rd)
        raw=bpd['RECENT'].copy(); raw[pd]*=np.exp(dr); metrics_raw[name]=float((-np.log2(raw)).mean())
        cq=data['q'][ca]; evidence=[float((cr[cq==q]/math.log(2)).sum()) for q in range(5)]
        gamma=old.gamma_from_evidence(evidence); gates[name]={'evidence_bits':evidence,'gamma':gamma.tolist()}
        full=bpd['RECENT'].copy(); full[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*np.exp(dr); predictions[name]=full
        return full,gamma

    evaluate('ROOT',root_model,None,None)
    for name,(variant,joint) in core.program.MODELS.items():
        Xf,defs=features.get(data,ta,variant); Xv,_=features.get(data,va,variant)
        candidates=core.program.family(defs,variant,joint)
        selected,scan=core.select(Xf,Xv,candidates,rt,rv,root); del Xf,Xv
        Xg,_=features.get(data,ga,variant); model=core.refit(selected,Xg,rg,root); del Xg
        models[name]=model; definitions[name]=defs; scans[name]=scan
        Xc,_=features.get(data,ca,variant); Xd,_=features.get(data,da,variant)
        full,gamma=evaluate(name,model,Xc,Xd); del Xc,Xd
        if name in ('TRUE_JOINT','UNDIR_JOINT'):
            Xs,_=features.get(data,da,variant,True)
            sr=core.log_ratio(model,Xs,rd)
            swapped=bpd['RECENT'].copy(); swapped[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*np.exp(sr)
            if name=='TRUE_JOINT': predictions['SWAP']=swapped
            else:
                Xoriginal,_=features.get(data,da,variant)
                assert np.array_equal(Xs,Xoriginal) and np.array_equal(swapped,full)
            del Xs
    costs['source_state_payload_bytes_all_books']=features.payload
    costs['source_state_host_item_bytes_estimate_all_books']=features.host_state_bytes
    costs['source_endpoint_cache_array_bytes_all_books']=sum(x.nbytes for vs in features.cache.values() for x in vs)
    costs['source_inner_cache_array_bytes_all_books']=sum(x.nbytes for x in features.internal.values())
    source_positions={'GROW':core.position_stats(data,ga,words),'DEV':core.position_stats(data,da,words)}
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
    (HERE/'MODEL.json').write_text(json.dumps(dict(models=models,definitions=definitions,scans=scans,output_pool=pool,pool_support=pool_support,root_inner=root),indent=2),encoding='utf8')
    result=dict(status=status,prerequisites=proof,source_prerequisites=source_proof,source_positions=source_positions,metrics=metrics,raw_bpc=metrics_raw,gate=gates,quality_gates=gates_quality,document_ci=ci,documents=docs,counts=counts,inner_fit_doc_indices=train_docs,inner_select_doc_indices=val_docs,input_pass=bool(input_pass),output_pool=pool,pool_support=pool_support,model_sha256=old.sha(HERE/'MODEL.json'),metadata=meta,original_baselines_reproduced=True,costs=costs,parent_archives_sha256={n:old.sha(HERE/n) for n in ('TABLES_INNER.npz','TABLES_GROW.npz')},selected={k:dict(features=v['features'],query=v['query'],theta=v['theta']) for k,v in models.items()},correction_parameter_bound=4,claim_boundary='Common canonical legal Fork pool; input structure comparison only; exposed exploratory DEV.')
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ('status','counts','metrics','quality_gates','selected')}))


if __name__=='__main__': main()
