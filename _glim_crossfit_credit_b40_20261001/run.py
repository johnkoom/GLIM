"""Paired IN/OUT document teachers; fixed B38 full-parent evaluation."""
import json,math
from pathlib import Path
import core,preflight
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; old=core.old
previous_run=core.module('b38_run_parts',ROOT/'_glim_internal_read_b38_20261001/run.py')

def routing_prerequisites(codec):
    ni=codec.fork_between(0,112); lo,hi,mid=map(int,codec.nodes[ni,:3]); ix=np.arange(11000); z=(ix//100%2).astype(np.uint8)
    data=dict(doc=(ix//2750).astype(np.int64),y=np.where(ix%100<np.where(z==0,55,45),0xac00+codec.order[mid],0xac00+codec.order[lo]))
    mapping={0:0,1:1,2:0,3:1}
    class ToyParent:
        def __init__(self,b): self.codec=codec; self.b=b
        def mass(self,data,rows,ids): return np.tile([.98*(1-self.b),.98*self.b],(len(rows),1))
    tagged=[ToyParent(.4),ToyParent(.6)]
    for protocol in ('IN','OUT'):
        R=core.teacher_relations(data,ix,tagged,[ni],mapping,protocol)
        expected=np.asarray([.4 if (mapping[int(d)]^(protocol=='OUT'))==0 else .6 for d in data['doc']])
        assert np.allclose(R['info'][0]['b'],expected,atol=1e-15,rtol=0)
        X=np.column_stack((ix%2,z)).astype(np.uint8)
        W=core.teacher_relations(data,ix,[ToyParent(.5),ToyParent(.5)],[ni],mapping,protocol)
        root=core.root_choice(W,W); selected,_=core.select(X,X,[(0,),(1,)],W,W,root)
        assert selected is not None and selected['features']==[1]
        null_data=dict(data); null_data['y']=np.where(ix%2,0xac00+codec.order[mid],0xac00+codec.order[lo])
        NX=np.column_stack((ix//2%2,ix//4%2)).astype(np.uint8); N=core.teacher_relations(null_data,ix,[ToyParent(.5),ToyParent(.5)],[ni],mapping,protocol)
        nr=core.root_choice(N,N); ns,_=core.select(NX,NX,[(0,),(1,)],N,N,nr); assert ns is None and nr['query'] is None
    return dict(status='PASS',teacher_routing=True,weak_source_selected=True,NULL_no_source=True)

def normalization(data,row,tables,codec):
    y=np.arange(0xac00,0xd7a4,dtype=np.uint64); p=np.full(11172,old.UNIFORM); outside=(0x110000-2048+1-11172)*old.UNIFORM
    for n,alpha in zip(core.bridge.NAMES,core.bridge.ALPHA):
        a=0 if n=='U' else int(old.addresses(data,n)[row]); c,total=tables[n].lookup(np.full(11172,a,dtype=np.uint64),y)
        assert np.all(total==total[0]); outside=(int(total[0])-int(c.sum())+alpha*outside)/(int(total[0])+alpha); p=(c+alpha*p)/(total+alpha)
    assert np.all(p>0) and outside>0 and abs(p.sum()+outside-1)<1e-12
    return dict(row=int(row),sum=float(p.sum()+outside),positive=True)

def teacher_bundle(data,allrows,active,foldlist,codec,pool,label):
    parents=[]; teacher_records=[]; mapping={di:i for i,ds in enumerate(foldlist) for di in ds}
    for i,docs in enumerate(foldlist):
        rr=allrows[np.isin(data['doc'][allrows],docs)]; tables=old.base_model(data,rr); parent=core.PrefixParent(tables,codec)
        arrays={}
        for name,t in tables.items(): t.save(arrays,name)
        filename=f'TEACHER_{label}_{i}.npz'; np.savez(HERE/filename,**arrays)
        teacher_records.append(dict(fold=i,docs=docs,symbols=len(rr),active_symbols=int((data['q'][rr]>=0).sum()),parent_arrays_bytes=sum(getattr(t,k).nbytes for t in tables.values() for k in ('address','total','key','count')),index_bytes={n:index.logical_bytes() for n,index in parent.index.items()},archive=filename,archive_sha256=old.sha(HERE/filename),normalization=normalization(data,int(active[0]),tables,codec)))
        parents.append(parent)
    for fold,docs in enumerate(foldlist):
        assert set(docs).isdisjoint(teacher_records[1-fold]['docs']) and set(docs)==set(teacher_records[fold]['docs'])
    R={p:core.teacher_relations(data,active,parents,pool,mapping,p) for p in ('IN','OUT')}
    for a,b in zip(R['IN']['info'],R['OUT']['info']): assert np.array_equal(a['rows'],b['rows']) and np.array_equal(a['t'],b['t'])
    return R,teacher_records

def report(predictions,raw,gates,models,data,dev,novel,input_pass):
    loss={k:-np.log2(p) for k,p in predictions.items()}; metrics=old.summarize(loss,data,dev,novel)
    best=min(('BASE','RECENT','PAIR','ROOT','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT'),key=lambda k:metrics[k]['bpc']); docs=[]
    for di in sorted(set(data['doc'][dev])):
        mask=data['doc'][dev]==di; docs.append(dict(doc_index=int(di),n=int(mask.sum()),bits={k:float(v[mask].sum()) for k,v in loss.items()}))
    ns=np.asarray([d['n'] for d in docs]); delta=np.asarray([d['bits'][best]-d['bits']['TRUE_JOINT'] for d in docs]); ix=np.random.default_rng(3101).integers(0,len(docs),(1000,len(docs))); estimates=delta[ix].sum(axis=1)/ns[ix].sum(axis=1)
    ci=dict(lower=float(np.quantile(estimates,.025)),upper=float(np.quantile(estimates,.975)),positive_documents=int((delta>0).sum()),negative_documents=int((delta<0).sum()),comparator=best)
    status,quality=previous_run.decide(metrics,ci,models,input_pass)
    return dict(status=status,metrics=metrics,raw_bpc=raw,gate=gates,document_ci=ci,quality_gates=quality,documents=docs,selected={k:{f:v[f] for f in ('features','query','theta')} for k,v in models.items()})

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(old.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    sourceproof=preflight.check(core); primitive=previous_run.prerequisites(); codec=core.codec_load(); routing=routing_prerequisites(codec)
    prev=json.loads((ROOT/'_glim_internal_read_b38_20261001/RESULT.json').read_text(encoding='utf8')); frozen=json.loads((HERE/'FOLDS.json').read_text(encoding='utf8'))
    data,words,meta=old.dataset(); assert meta==prev['metadata']; train,val,td,vd=previous_run.inner_split(data,meta); assert td==prev['inner_fit_doc_indices'] and vd==prev['inner_select_doc_indices']
    g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ta=train[data['q'][train]>=0]; va=val[data['q'][val]>=0]; ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]; pd=np.flatnonzero(data['q'][dev]>=0)
    ifolds=core.folds(meta,td); gfolds=core.folds(meta,sorted(set(map(int,data['doc'][g])))); assert ifolds==frozen['inner'] and gfolds==frozen['grow']
    pool,support=core.pool_for(data,ta,codec); assert pool==prev['output_pool'] and support==prev['pool_support']
    rt,itcost=teacher_bundle(data,train,ta,ifolds,codec,pool,'INNER'); rg,gtcost=teacher_bundle(data,g,ga,gfolds,codec,pool,'GROW')
    # Full evaluation parents are exactly B38 archives, never the reduced teachers.
    tablesets={}
    for label in ('INNER','GROW'):
        archive=np.load(ROOT/f'_glim_internal_read_b38_20261001/TABLES_{label}.npz',allow_pickle=False); tables={}
        for name in ('U','c1','c2','u','RECENT','PAIR'):
            t=old.Table.__new__(old.Table)
            for f in ('address','total','key','count'): setattr(t,f,archive[name+'_'+f])
            tables[name]=t
        tablesets[label]=tables
    ip=core.PrefixParent(tablesets['INNER'],codec); gp=core.PrefixParent(tablesets['GROW'],codec)
    rv=core.relations(data,va,ip,pool); rc=core.relations(data,ca,gp,pool); rd=core.relations(data,da,gp,pool)
    costs=dict(teachers_inner=itcost,teachers_grow=gtcost,full_inner_index_bytes={n:x.logical_bytes() for n,x in ip.index.items()},full_grow_index_bytes={n:x.logical_bytes() for n,x in gp.index.items()},codec_archive_bytes=(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz').stat().st_size,relation_arrays_bytes=sum(sum(v.nbytes for s in R['info'] for v in s.values()) for R in (*rt.values(),*rg.values(),rv,rc,rd)))
    del ip,gp
    features=core.program.Features(words,old.codebooks()); models={}; scans={}; roots={}; definitions={}; predictions={}; raw={}; gates={}; choices={}
    for p in ('IN','OUT'):
        roots[p]=core.root_choice(rt[p],rv); models[p]={'ROOT':core.refit(None,None,rg[p],roots[p])}; scans[p]={}; choices[p]={}; raw[p]={}; gates[p]={}
    for name,(variant,joint) in core.program.MODELS.items():
        Xf,defs=features.get(data,ta,variant); Xv,_=features.get(data,va,variant); candidates=core.program.family(defs,variant,joint); definitions[name]=defs
        for p in ('IN','OUT'): choices[p][name],scans[p][name]=core.select(Xf,Xv,candidates,rt[p],rv,roots[p])
        del Xf,Xv
    # Freeze source choices before any CAL/DEV probability or evidence is computed.
    (HERE/'INNER_SELECTION.json').write_text(json.dumps(dict(choices=choices,roots=roots),indent=2),encoding='utf8'); choice_sha=old.sha(HERE/'INNER_SELECTION.json')
    bpc=old.base_predictions(data,cal,tablesets['GROW']); bpd=old.base_predictions(data,dev,tablesets['GROW'])
    for name in ('BASE','RECENT','PAIR'): assert abs((-np.log2(bpd[name])).mean()-prev['metrics'][name]['bpc'])<1e-12
    for p in ('IN','OUT'): predictions[p]=dict(bpd)
    def evaluate(p,name,model,Xc,Xd):
        cr=core.log_ratio(model,Xc,rc); dr=core.log_ratio(model,Xd,rd); un=bpd['RECENT'].copy(); un[pd]*=np.exp(dr); raw[p][name]=float((-np.log2(un)).mean()); cq=data['q'][ca]
        evidence=[float((cr[cq==q]/math.log(2)).sum()) for q in range(5)]; gamma=old.gamma_from_evidence(evidence); gates[p][name]=dict(evidence_bits=evidence,gamma=gamma.tolist()); final=bpd['RECENT'].copy(); final[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*np.exp(dr); assert np.all((final>0)&(final<=1)); predictions[p][name]=final; return gamma
    for p in ('IN','OUT'): evaluate(p,'ROOT',models[p]['ROOT'],None,None)
    for name,(variant,joint) in core.program.MODELS.items():
        for p in ('IN','OUT'):
            selected=choices[p][name]; Xg,_=features.get(data,ga,variant); model=core.refit(selected,Xg,rg[p],roots[p]); models[p][name]=model; del Xg
            Xc,_=features.get(data,ca,variant); Xd,_=features.get(data,da,variant); gamma=evaluate(p,name,model,Xc,Xd)
            if name in ('TRUE_JOINT','UNDIR_JOINT'):
                Xs,_=features.get(data,da,variant,True); swapped=bpd['RECENT'].copy(); swapped[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*np.exp(core.log_ratio(model,Xs,rd))
                if name=='TRUE_JOINT': predictions[p]['SWAP']=swapped
                else: assert np.array_equal(Xs,Xd) and np.array_equal(swapped,predictions[p][name])
                del Xs
            del Xc,Xd
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0)); novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])]); counts=prev['counts']; assert len(g)==counts['grow_symbols'] and len(ta)==counts['inner_fit_active'] and len(va)==counts['inner_select_active']
    assert int(novel.sum())==counts['new_word_positions']; protocols={p:report(predictions[p],raw[p],gates[p],models[p],data,dev,novel,bool(prev['input_pass'])) for p in ('IN','OUT')}
    costs.update(source_state_payload_bytes_all_books=features.payload,source_state_host_item_bytes_estimate_all_books=features.host_state_bytes,source_endpoint_cache_array_bytes_all_books=sum(v.nbytes for vals in features.cache.values() for v in vals),source_inner_cache_array_bytes_all_books=sum(v.nbytes for v in features.internal.values()))
    comparisons=dict(out_minus_in_gain=protocols['IN']['metrics']['TRUE_JOINT']['bpc']-protocols['OUT']['metrics']['TRUE_JOINT']['bpc'],out_vs_b38_gain=prev['metrics']['TRUE_JOINT']['bpc']-protocols['OUT']['metrics']['TRUE_JOINT']['bpc'])
    out_quality=protocols['OUT']['quality_gates']['all_gates_pass']; comparison_gate=all(v>=.002 for v in comparisons.values())
    status='RELATION_CROSSFIT_SIGNAL_EXPLORATORY' if out_quality and comparison_gate else 'LIMITED_SIGNAL' if protocols['OUT']['status']=='LIMITED_SIGNAL' or out_quality else 'NO_GAIN_IN_SCOPE'
    saved=dict(protocols={p:dict(models=models[p],scans=scans[p],root_inner=roots[p],definitions=definitions,output_pool=pool) for p in ('IN','OUT')},output_pool=pool)
    (HERE/'MODEL.json').write_text(json.dumps(saved,indent=2),encoding='utf8')
    result=dict(status=status,protocols=protocols,comparisons=comparisons,comparison_gate=comparison_gate,metadata=meta,counts=counts,input_pass=prev['input_pass'],inner_fit_doc_indices=td,inner_select_doc_indices=vd,folds=frozen,output_pool=pool,prerequisites=primitive,source_prerequisites=sourceproof,teacher_prerequisites=routing,costs=costs,inner_selection_sha256=choice_sha,model_sha256=old.sha(HERE/'MODEL.json'),original_B38_result_sha256=old.sha(ROOT/'_glim_internal_read_b38_20261001/RESULT.json'),original_baselines_reproduced=True,claim_boundary='Exposed DEV; changed Credit teachers only, not GLIM invention or final generalization')
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8'); print(json.dumps({'status':status,'comparisons':comparisons,'protocols':{p:{k:protocols[p][k] for k in ('status','selected','raw_bpc')} for p in protocols}}))
if __name__=='__main__': main()
