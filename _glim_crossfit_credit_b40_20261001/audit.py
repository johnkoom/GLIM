"""Independent B40 Counter/string paired-protocol audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
s=importlib.util.spec_from_file_location('b38_independent',ROOT/'_glim_internal_read_b38_20261001/audit.py'); ref=importlib.util.module_from_spec(s); s.loader.exec_module(ref)

def split(meta,ids):
    groups=defaultdict(list); out=[[],[]]
    for di in ids: groups[meta['documents'][di]['author']].append(di)
    for author in sorted(groups):
        seq=sorted(groups[author],key=lambda di:meta['documents'][di]['id']); parity=1 if len(out[0])>len(out[1]) else 0
        out[parity].extend(seq[::2]); out[1-parity].extend(seq[1::2])
    return out

def teacher_normalization(data,row,tables):
    y=range(0xac00,0xd7a4); p=np.full(11172,ref.ref.UNIFORM); nonhan=(0x110000-2048+1-11172)*ref.ref.UNIFORM
    for name,alpha in zip(ref.NAMES,ref.ALPHA):
        address=0 if name=='U' else int(ref.ref.address(data,name)[row]); counter,total=tables[name]; n=total.get(address,0); counts=np.asarray([counter.get((address,v),0) for v in y]); nonhan=(n-int(counts.sum())+alpha*nonhan)/(n+alpha); p=(counts+alpha*p)/(n+alpha)
    assert np.all(p>0) and nonhan>0 and abs(p.sum()+nonhan-1)<1e-12
    return p.sum()+nonhan

def cross(data,allrows,active,folds,nodes,pool,rank,label,record):
    observed=data['y'][active]; ranked=np.asarray([rank[int(y)-0xac00] if 0xac00<=y<=0xd7a3 else -1 for y in observed]); output={}
    for p in ('IN','OUT'):
        infos=[]
        for ni in pool:
            lo,hi,mid=map(int,nodes[ni,:3]); r=np.flatnonzero((ranked>=lo)&(ranked<hi)); infos.append(dict(rows=r,t=(ranked[r]>=mid).astype(float),b=np.full(len(r),np.nan)))
        output[p]=dict(n=len(active),info=infos)
    for teacher in (0,1):
        rr=allrows[np.isin(data['doc'][allrows],folds[teacher])]; ts=ref.reference.build(data,rr); e=record[teacher]; assert e['docs']==folds[teacher] and e['symbols']==len(rr) and e['active_symbols']==int((data['q'][rr]>=0).sum())
        assert set(data['doc'][rr])==set(folds[teacher]) and set(folds[teacher]).isdisjoint(folds[1-teacher])
        arc=np.load(HERE/e['archive'],allow_pickle=False); assert ref.ref.sha(HERE/e['archive'])==e['archive_sha256']
        for name,(counts,totals) in ts.items(): ref.ref.verify_table(counts,arc,name)
        assert sum(16*(len(c)+len(t)) for c,t in ts.values())==e['parent_arrays_bytes']
        assert {n:16*sum(0xac00<=y<=0xd7a3 for (a,y) in ts[n][0])+8 for n in ref.NAMES}==e['index_bytes']
        assert abs(teacher_normalization(data,e['normalization']['row'],ts)-e['normalization']['sum'])<1e-12 and e['normalization']['positive']
        projected=ref.projections(ts,nodes,pool,rank)
        for p in ('IN','OUT'):
            observation_docs=folds[teacher if p=='IN' else 1-teacher]; positions=np.flatnonzero(np.isin(data['doc'][active],observation_docs)); r=ref.relations(data,active[positions],projected,nodes,pool,rank)
            for dest,src in zip(output[p]['info'],r['info']):
                glob=positions[src['rows']]; ix=np.searchsorted(dest['rows'],glob); assert np.array_equal(dest['rows'][ix],glob) and np.array_equal(dest['t'][ix],src['t']); dest['b'][ix]=src['b']
        del projected,ts,arc
    for p in output:
        for info in output[p]['info']: assert np.all(np.isfinite(info['b'])&(info['b']>0)&(info['b']<1))
    return output

def root_check(R,V,saved):
    _,G,H=ref.moment(R,np.zeros(R['n'],dtype=np.uint8)); theta=ref.theta(G,H)[0]; gains=np.asarray([ref.ll(theta[j],info).sum() for j,info in enumerate(V['info'])]); Q=max(6,len(theta)); cost=max(math.log2(Q)+math.log2(3)+math.log2(R['n'])+1,math.log2(Q)+.5*math.log2(R['n'])+1); j=int(np.argmax(gains)); take=gains[j]>cost
    assert saved['query']==(j if take else None) and abs(saved['select_gain_bits']-(gains[j] if take else 0))<1e-6 and abs(saved['penalty_bits']-cost)<1e-10
    assert np.allclose(saved['all_theta_inner'],theta,atol=1e-10,rtol=0) and np.allclose(saved['all_select_gain_bits'],gains,atol=1e-6,rtol=0)
    return dict(query=j if take else None,select_gain_bits=float(gains[j]) if take else 0.)

def refit_check(model,X,R,root):
    j=model['query']; assert j==(root['query'] if model['features'] is None else j)
    if j is None: assert model['features'] is None and model['theta']==[0.]*4; return
    code=np.zeros(R['n'],dtype=np.uint8) if model['features'] is None else ref.reference.code(X,model['features']); N,G,H=ref.moment(R,code); co=ref.theta(G,H)[:,j]
    if model['features'] is None: assert np.allclose(model['theta'],[co[0]]*4,atol=1e-10,rtol=0)
    else:
        assert np.array_equal(N[:,j],model['moment_N']) and np.allclose(G[:,j],model['moment_G'],atol=1e-6,rtol=0) and np.allclose(H[:,j],model['moment_H'],atol=1e-6,rtol=0) and np.allclose(model['theta'],co,atol=1e-10,rtol=0)

def verify_metrics(predictions,result,data,dev,novel,saved):
    loss={k:-np.log2(p) for k,p in predictions.items()}; q=data['q'][dev]; metrics={}
    for name,v in loss.items():
        assert np.all(np.isfinite(v))
        metrics[name]=dict(bpc=float(v.mean()),bits=float(v.sum()),active_bits_per_position=float(v[q>=0].mean()),nonempty_bits_per_position=float(v[q>0].mean()),new_word_bits_per_position=float(v[novel].mean()),new_word_nonempty_bits_per_position=float(v[novel&(q>0)].mean()))
        assert all(abs(value-result['metrics'][name][key])<1e-7 for key,value in metrics[name].items())
    names=('BASE','RECENT','PAIR','ROOT','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT'); best=min(names,key=lambda k:metrics[k]['bpc']); docs=[]
    for di in sorted(set(data['doc'][dev])):
        mask=data['doc'][dev]==di; docs.append(dict(doc_index=int(di),n=int(mask.sum()),bits={k:float(v[mask].sum()) for k,v in loss.items()}))
    for a,b in zip(docs,result['documents']): assert a['doc_index']==b['doc_index'] and a['n']==b['n'] and all(abs(v-b['bits'][k])<1e-7 for k,v in a['bits'].items())
    ns=np.asarray([d['n'] for d in docs]); delta=np.asarray([d['bits'][best]-d['bits']['TRUE_JOINT'] for d in docs]); rng=np.random.default_rng(3101); estimates=[]
    for _ in range(1000):
        ix=rng.integers(0,len(docs),len(docs)); estimates.append(delta[ix].sum()/ns[ix].sum())
    ci=dict(lower=float(np.quantile(estimates,.025)),upper=float(np.quantile(estimates,.975)),positive_documents=int((delta>0).sum()),negative_documents=int((delta<0).sum()),comparator=best)
    assert ci['comparator']==result['document_ci']['comparator'] and all(abs(ci[k]-result['document_ci'][k])<1e-9 for k in ('lower','upper','positive_documents','negative_documents'))
    gains={k:metrics[k]['bpc']-metrics['TRUE_JOINT']['bpc'] for k in (*names,'TRUE_SINGLE','SHUFFLE_JOINT','TOKEN_JOINT','JAMO_JOINT','SWAP')}; layers={k:metrics['CURRENT_JOINT'][k]-metrics['TRUE_JOINT'][k] for k in ('nonempty_bits_per_position','new_word_bits_per_position')}; passed=gains[best]>=.002 and ci['lower']>0 and gains['TRUE_SINGLE']>=.002 and all(v>=.005 for v in layers.values()) and all(gains[k]>=.002 for k in ('SHUFFLE_JOINT','TOKEN_JOINT','SWAP')); signal=saved['models']['TRUE_JOINT']['features'] is not None and any(gains[k]>0 for k in ('CURRENT_JOINT','ROOT','RECENT'))
    status='RELATION_RESIDUAL_SIGNAL_EXPLORATORY' if passed else 'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE'
    assert status==result['status'] and passed==result['quality_gates']['all_gates_pass']; return passed

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(ref.ref.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8')); assert ref.ref.sha(HERE/'MODEL.json')==result['model_sha256']; prev=json.loads((ROOT/'_glim_internal_read_b38_20261001/RESULT.json').read_text(encoding='utf8')); assert ref.ref.sha(ROOT/'_glim_internal_read_b38_20261001/RESULT.json')==result['original_B38_result_sha256']
    choice=json.loads((HERE/'INNER_SELECTION.json').read_text(encoding='utf8')); assert ref.ref.sha(HERE/'INNER_SELECTION.json')==result['inner_selection_sha256']
    for p in ('IN','OUT'):
        assert choice['roots'][p]==saved['protocols'][p]['root_inner']
        for name,c in choice['choices'][p].items():
            model=saved['protocols'][p]['models'][name]
            if c is None: assert model['features'] is None
            else: assert all(model[k]==v for k,v in c.items())
    data,words,meta=ref.ref.reconstruct(); assert meta==prev['metadata']==result['metadata']; td=result['inner_fit_doc_indices']; vd=result['inner_select_doc_indices']; assert td==prev['inner_fit_doc_indices'] and vd==prev['inner_select_doc_indices']; tr=np.flatnonzero(np.isin(data['doc'],td)); vr=np.flatnonzero(np.isin(data['doc'],vd)); g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2); ta=tr[data['q'][tr]>=0]; va=vr[data['q'][vr]>=0]; ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]; pd=np.flatnonzero(data['q'][dev]>=0)
    foldlists={'inner':split(meta,td),'grow':split(meta,sorted(set(map(int,data['doc'][g]))))}; assert all(foldlists[k]==result['folds'][k] for k in foldlists)
    for label,rr in (('inner',tr),('grow',g)):
        stats=[dict(documents=len(ds),symbols=int(np.isin(data['doc'][rr],ds).sum()),active_symbols=int((np.isin(data['doc'][rr],ds)&(data['q'][rr]>=0)).sum())) for ds in foldlists[label]]; assert stats==result['folds'][label+'_counts']
    codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes,order,rank=codec['nodes'],codec['order'],codec['rank']; pool,_=ref.independent_pool(data,ta,nodes,rank); assert pool==prev['output_pool']==result['output_pool']==saved['output_pool']; cb=ref.ref.books()
    R=cross(data,tr,ta,foldlists['inner'],nodes,pool,rank,'INNER',result['costs']['teachers_inner']); RG=cross(data,g,ga,foldlists['grow'],nodes,pool,rank,'GROW',result['costs']['teachers_grow']); print('Independent fold teachers and archives verified',flush=True)
    inner=ref.reference.build(data,tr); ip=ref.projections(inner,nodes,pool,rank); V=ref.relations(data,va,ip,nodes,pool,rank)
    arc=np.load(ROOT/'_glim_internal_read_b38_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in inner.items(): ref.ref.verify_table(counts,arc,name)
    assert {n:16*sum(0xac00<=y<=0xd7a3 for (a,y) in inner[n][0])+8 for n in ref.NAMES}==result['costs']['full_inner_index_bytes']; del inner,ip,arc
    tables=ref.reference.build(data,g); gp=ref.projections(tables,nodes,pool,rank); RC=ref.relations(data,ca,gp,nodes,pool,rank); RD=ref.relations(data,da,gp,nodes,pool,rank); del gp
    arc=np.load(ROOT/'_glim_internal_read_b38_20261001/TABLES_GROW.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items(): ref.ref.verify_table(counts,arc,name)
    assert {n:16*sum(0xac00<=y<=0xd7a3 for (a,y) in tables[n][0])+8 for n in ref.NAMES}==result['costs']['full_grow_index_bytes']; del arc
    BC=ref.reference.base_p(data,cal,tables); BD=ref.reference.base_p(data,dev,tables); roots={p:root_check(R[p],V,saved['protocols'][p]['root_inner']) for p in ('IN','OUT')}; predictions={p:dict(BD) for p in ('IN','OUT')}; proofs={p:{} for p in ('IN','OUT')}
    def evaluate(p,name,model,Xc,Xd):
        cr=ref.ratio(model,Xc,RC); dr=ref.ratio(model,Xd,RD); q=data['q'][ca]; evidence=np.asarray([np.log2(cr[q==i]).sum() for i in range(5)]); gamma=1/(1+np.exp2(np.clip(10-evidence,-1023,1023))); report=result['protocols'][p]
        assert np.allclose(evidence,report['gate'][name]['evidence_bits'],atol=1e-7,rtol=0) and np.allclose(gamma,report['gate'][name]['gamma'],atol=1e-9,rtol=0)
        raw=BD['RECENT'].copy(); raw[pd]*=dr; assert abs((-np.log2(raw)).mean()-report['raw_bpc'][name])<1e-10
        final=BD['RECENT'].copy(); final[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*dr; predictions[p][name]=final; return gamma
    for p in ('IN','OUT'):
        model=saved['protocols'][p]['models']['ROOT']; refit_check(model,None,RG[p],roots[p]); evaluate(p,'ROOT',model,None,None)
    for name,(variant,joint) in ref.prior.CONFIG.items():
        Xf,defs=ref.prior.independent_features(data,ta,words,variant,cb); Xv,_=ref.prior.independent_features(data,va,words,variant,cb); Xg,_=ref.prior.independent_features(data,ga,words,variant,cb); Xc,_=ref.prior.independent_features(data,ca,words,variant,cb); Xd,_=ref.prior.independent_features(data,da,words,variant,cb); candidates=ref.prior.registered(defs,variant,joint)
        for p in ('IN','OUT'):
            ps=saved['protocols'][p]; assert defs==ps['definitions'][name]; model=ps['models'][name]; proofs[p][name]=ref.select_audit(Xf,Xv,candidates,R[p],V,roots[p],model,ps['scans'][name]); refit_check(model,Xg,RG[p],roots[p]); gamma=evaluate(p,name,model,Xc,Xd)
            if name in ('TRUE_JOINT','UNDIR_JOINT'):
                Xs,_=ref.prior.independent_features(data,da,words,variant,cb,True); swapped=BD['RECENT'].copy(); swapped[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*ref.ratio(model,Xs,RD)
                if name=='TRUE_JOINT': predictions[p]['SWAP']=swapped
                else: assert np.array_equal(Xs,Xd) and np.array_equal(swapped,predictions[p][name])
                del Xs
        del Xf,Xv,Xg,Xc,Xd
        print('Verified '+name,flush=True)
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0)); novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])]); newids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    counts=dict(grow_symbols=len(g),inner_fit_symbols=len(tr),inner_select_symbols=len(vr),inner_fit_active=len(ta),inner_select_active=len(va),dev_symbols=len(dev),dev_documents=len(set(data['doc'][dev])),dev_author_keys=2,new_word_positions=int(novel.sum()),new_word_documents=len(set(data['doc'][dev][novel])),new_word_values=len(newids),new_word_nonempty_positions=int((novel&(data['q'][dev]>0)).sum())); assert counts==result['counts']==prev['counts']; input_pass=counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and counts['new_word_documents']>=8 and len(newids)>=20 and counts['new_word_nonempty_positions']>=200; assert bool(input_pass)==result['input_pass']
    passed={}; norms={}
    for p in ('IN','OUT'):
        passed[p]=verify_metrics(predictions[p],result['protocols'][p],data,dev,novel,saved['protocols'][p]); ref.result_global=result['protocols'][p]; norms[p]=ref.normalization(data,[int(ca[0]),int(ca[-1]),int(da[0]),int(da[-1])],tables,pool,nodes,order,saved['protocols'][p],words,cb)
    comparisons=dict(out_minus_in_gain=result['protocols']['IN']['metrics']['TRUE_JOINT']['bpc']-result['protocols']['OUT']['metrics']['TRUE_JOINT']['bpc'],out_vs_b38_gain=prev['metrics']['TRUE_JOINT']['bpc']-result['protocols']['OUT']['metrics']['TRUE_JOINT']['bpc']); assert comparisons==result['comparisons']; cgate=all(v>=.002 for v in comparisons.values()); status='RELATION_CROSSFIT_SIGNAL_EXPLORATORY' if passed['OUT'] and cgate else 'LIMITED_SIGNAL' if result['protocols']['OUT']['status']=='LIMITED_SIGNAL' or passed['OUT'] else 'NO_GAIN_IN_SCOPE'; assert status==result['status'] and cgate==result['comparison_gate']
    assert result['teacher_prerequisites']==dict(status='PASS',teacher_routing=True,weak_source_selected=True,NULL_no_source=True)
    assert result['costs']['source_inner_cache_array_bytes_all_books']==len(words)*(58+58+58+68) and result['costs']['source_endpoint_cache_array_bytes_all_books']==2*len(words)*(58+58+58+68)
    payload={n:sum(4+(len(w)*(68 if n=='JAMO' else 58)+7)//8 for w in words) for n in cb}; assert payload==result['costs']['source_state_payload_bytes_all_books']
    # Main stores residual and variance alongside the three reference arrays.
    expectedbytes=sum(sum(s[k].nbytes for k in ('rows','b','t'))+2*s['b'].nbytes for R0 in (*R.values(),*RG.values(),V,RC,RD) for s in R0['info']); assert expectedbytes==result['costs']['relation_arrays_bytes']
    out=dict(status='PASS',independent_Counter_teachers=True,document_exclusion_verified=True,all_candidate_Fork_moments=proofs,refit_CAL_DEV_CI_gates=True,normalization=norms,UNDIR_swap_exact=True,teacher_costs_verified=True,result_sha256=ref.ref.sha(HERE/'RESULT.json')); (HERE/'AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
