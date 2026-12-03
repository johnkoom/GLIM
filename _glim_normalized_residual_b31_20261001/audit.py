"""Independent Counter projections, string predicates and normalized likelihood audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('ordered_reference',ROOT/'_glim_ordered_endpoints_b29_20261001/audit.py')
prior=importlib.util.module_from_spec(spec); spec.loader.exec_module(prior)
ref=prior.ref
GRID=(0.,-1.,1.); PROJECTIONS={}


def build(data,rows):
    out={}
    for name in ('U','c1','c2','u','RECENT','PAIR'):
        r=rows if name in ('U','c1','c2') else rows[data['q'][rows]>=0]
        a=np.zeros(len(r),dtype=np.int64) if name=='U' else ref.address(data,name)[r]
        pairs=ref.ledger(a,data['y'][r]); totals=Counter()
        for (address,y),n in pairs.items(): totals[address]+=n
        out[name]=(pairs,totals)
    return out


def base_p(data,rows,tables):
    y=data['y'][rows]; active=np.flatnonzero(data['q'][rows]>=0)
    c,n=tables['U']; p=ref.probability(c,n,np.zeros(len(rows)),y,ref.UNIFORM,1)
    for name in ('c1','c2'):
        c,n=tables[name]; p=ref.probability(c,n,data[name][rows],y,p,16)
    c,n=tables['u']; p[active]=ref.probability(c,n,data['u'][rows][active],y[active],p[active],32)
    recent=p.copy(); c,n=tables['RECENT']; recent[active]=ref.probability(c,n,ref.address(data,'RECENT')[rows][active],y[active],p[active],32)
    pair=recent.copy(); c,n=tables['PAIR']; pair[active]=ref.probability(c,n,ref.address(data,'PAIR')[rows][active],y[active],recent[active],32)
    return {'BASE':p,'RECENT':recent,'PAIR':pair}


def flags(y,cb,bits):
    if not 0xac00<=y<=0xd7a3: return np.zeros(7)
    glyph=cb['TRUE'][y-0xac00]
    return np.asarray([1]+[int(glyph[-1-i]) for i in bits],dtype=float)


def masses(data,rows,tables,cb,bits):
    uniform=sum((flags(y,cb,bits) for y in range(0xac00,0xd7a4)),np.zeros(7))*ref.UNIFORM
    p=np.tile(uniform,(len(rows),1)); zero=np.zeros(7)
    for name,alpha in (('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)):
        c,n=tables[name]; key=id(c)
        if key not in PROJECTIONS:
            grouped=defaultdict(lambda:np.zeros(7)); cache={}
            for (a,y),number in c.items():
                if y not in cache: cache[y]=flags(y,cb,bits)
                grouped[a]+=number*cache[y]
            PROJECTIONS[key]=grouped
        a=np.zeros(len(rows),dtype=np.int64) if name=='U' else ref.address(data,name)[rows]
        count=np.asarray([PROJECTIONS[key].get(int(v),zero) for v in a]); total=np.asarray([n.get(int(v),0) for v in a])
        keep=data['q'][rows]>=0 if name in ('u','RECENT') else np.ones(len(rows),dtype=bool)
        p[keep]=(count[keep]+alpha*p[keep])/(total[keep,None]+alpha)
    return p


def relation(data,rows,words,cb,bits,tables,swap=False):
    p=masses(data,rows,tables,cb,bits)
    refs=np.asarray([[int(cb['TRUE'][ord(words[int(w)][-1])-0xac00][-1-i]) for i in bits] for w in data['a' if swap else 'b'][rows]])
    target=np.asarray([flags(int(y),cb,bits) for y in data['y'][rows]])
    b=np.where(refs,p[:,0,None]-p[:,1:],p[:,1:]); t=target[:,0,None]*(target[:,1:]!=refs)
    # Reference uses direct probabilities of both classes, rather than run's log1p form.
    LL=np.zeros((len(rows),6,3))
    for k,theta in enumerate(GRID):
        factor=math.exp(theta); normal=(1-b)+factor*b
        ratio=np.where(t,factor,1.)/normal
        LL[:,:,k]=np.log2(ratio)
    return b,t,LL


def code(X,fs):
    return X[:,fs[0]] if len(fs)==1 else X[:,fs[0]]+2*X[:,fs[1]]


def summarize_grid(LL,groups):
    out=np.zeros((4,6,3))
    for j in range(6):
        for k in (1,2): out[:,j,k]=np.bincount(groups,weights=LL[:,j,k],minlength=4)
    return out


def audit_selection(Xf,Xv,candidates,Lf,Lv,root,model,saved):
    winner=None; best=0.; checked=[]
    for ci,fs in enumerate(candidates):
        gf=code(Xf,fs); sizes=np.bincount(gf,minlength=4); present=np.flatnonzero(sizes)
        if len(present)<2 or min(sizes[present])<512:
            assert saved[ci] is None; checked.append(None); continue
        a=summarize_grid(Lf,gf); choices=np.argmax(a,axis=2); b=summarize_grid(Lv,code(Xv,fs))
        gains=[sum(b[g,j,choices[g,j]] for g in present) for j in range(6)]
        cost=(len(present)-1)*math.log2(len(candidates)*6)+len(present)*math.log2(3)+math.log2(len(Xf))+1
        scores=np.asarray(gains)-root['select_gain_bits']-cost; j=int(np.argmax(scores)); val=float(scores[j])
        assert abs(val-saved[ci])<1e-6
        checked.append(val)
        if val>best+1e-9: best=val; winner=(ci,fs,j,choices[:,j].tolist(),present.tolist(),float(gains[j]),cost)
    if model['features'] is None: assert winner is None
    else:
        ci=model['candidate_index']; fs=tuple(model['features']); j=model['query']
        assert tuple(candidates[ci])==fs and checked[ci]>=best-1e-6
        choices=np.argmax(summarize_grid(Lf,code(Xf,fs)),axis=2)[:,j].tolist()
        assert choices==model['theta_indices_inner'] and abs(model['score_bits']-checked[ci])<1e-6
    return {'all_candidates_checked':len(candidates),'winner_score_bits':best,'source_selected':model['features'] is not None}


def ratio(model,X,b,t):
    if model['query'] is None: return np.ones(len(b))
    group=np.zeros(len(b),dtype=np.uint8) if model['features'] is None else code(X,model['features'])
    factor=np.exp(np.asarray(GRID)[np.asarray(model['theta_indices'])[group]]); j=model['query']
    return np.where(t[:,j],factor,1)/((1-b[:,j])+factor*b[:,j])


def normalization(data,rows,tables,cb,bits):
    symbols=set(y for _,y in tables['U'][0])|set(range(0xac00,0xd7a4))
    target=np.asarray(sorted(symbols)); unseen=next(y for y in range(0x110001) if not 0xd800<=y<=0xdfff and y not in symbols)
    targets=np.append(target,unseen); remain=1/ref.UNIFORM-len(target)
    proofs=[]
    for row in rows:
        # Evaluate every possible distinct mass category; unlisted non-Hangul scalars all share uniform-backed probability.
        p=np.full(len(targets),ref.UNIFORM)
        for name,alpha in (('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)):
            c,n=tables[name]; a=0 if name=='U' else int(ref.address(data,name)[row])
            p=ref.probability(c,n,np.full(len(targets),a),targets,p,alpha)
        assert abs(p[:-1].sum()+remain*p[-1]-1)<1e-12
        w=data['b'][row]; refs=[int(cb['TRUE'][ord(words_global[int(w)][-1])-0xac00][-1-i]) for i in bits]
        masks=np.asarray([flags(int(y),cb,bits) for y in targets]); group=masks[:,0,None]*(masks[:,1:]!=refs)
        mass=(p[:,None]*group).sum(axis=0)
        projected=masses(data,np.asarray([row]),tables,cb,bits)[0]
        expected=np.where(refs,projected[0]-projected[1:],projected[1:])
        assert np.allclose(mass,expected,atol=1e-12,rtol=0)
        for j in range(6):
            for theta in GRID:
                q=p*np.where(group[:,j],math.exp(theta),1)/((1-mass[j])+math.exp(theta)*mass[j])
                assert np.all(q>0) and abs(q[:-1].sum()+remain*q[-1]-1)<1e-12
        proofs.append(int(row))
    return {'fully_accounted_legal_alphabet':int(1/ref.UNIFORM),'sampled_contexts':proofs,'queries':6,'theta_values':3,'positive_normalized':'PASS'}


def check_prerequisites(saved):
    cases=[]
    for x in range(2):
        for z in range(2):
            for e,n in ((0,1800),(1,200)): cases.append((x,z,e,n))
    cost=math.log2(12)+2*math.log2(3)+math.log2(8000)+1
    scores=[]
    for which in (0,1):
        groups=[]
        for c in (0,1):
            rows=[r for r in cases if r[which]==c]
            gains=[]
            for theta in GRID:
                value=0.
                for x,z,e,n in rows:
                    b=.5 if e else .001; t=e*z
                    value+=n*math.log2((math.exp(theta) if t else 1)/((1-b)+math.exp(theta)*b))
                gains.append(value)
            groups.append(max(gains))
        scores.append(sum(groups)-cost)
    assert abs(scores[0]-saved['duplicate_score_bits'])<1e-7 and abs(scores[1]-saved['residual_score_bits'])<1e-7
    assert scores[0]<0<scores[1] and saved['residual_selected_feature']==1
    # All-zero target relation has the same optimal -1 correction in both source branches.
    null_choices=[]
    for which in (0,1):
        for c in (0,1):
            gains=[sum(-n*math.log2((1-(.5 if e else .001))+math.exp(theta)*(.5 if e else .001)) for x,z,e,n in cases if (x,z)[which]==c) for theta in GRID]
            null_choices.append(int(np.argmax(gains)))
    assert null_choices==[1]*4
    assert saved['NULL_no_source_split'] and saved['normalized_positive'] and saved['same_group_odds_preserved'] and saved['fixed_parent_compose']
    return 'PASS_INDEPENDENT_FINITE_GRID'


def main():
    global words_global
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(ref.sha(Path(i['path']))==i['sha256'] for i in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    assert result['model_sha256']==ref.sha(HERE/'MODEL.json')
    primitive=check_prerequisites(result['prerequisites'])
    data,words,meta=ref.reconstruct(); words_global=words; assert result['metadata']==meta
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
    inner=build(data,tr); tables=build(data,g)
    _,_,Lf=relation(data,ta,words,cb,bits,inner); _,_,Lv=relation(data,vra,words,cb,bits,inner)
    bg,tg,Lg=relation(data,ga,words,cb,bits,tables); bc,tc,_=relation(data,ca,words,cb,bits,tables); bd,td,_=relation(data,da,words,cb,bits,tables)
    sums=Lf.sum(axis=0); choice=np.argmax(sums,axis=1); gains=Lv.sum(axis=0)[np.arange(6),choice]; cost=math.log2(6)+math.log2(3)+math.log2(len(ta))+1; j=int(np.argmax(gains))
    root={'query':j if gains[j]>cost else None,'theta_index':int(choice[j]) if gains[j]>cost else 0,'select_gain_bits':float(gains[j]) if gains[j]>cost else 0.,'penalty_bits':cost}
    assert root['query']==saved['root_inner']['query'] and abs(root['select_gain_bits']-saved['root_inner']['select_gain_bits'])<1e-6
    bcal=base_p(data,cal,tables); bdev=base_p(data,dev,tables); predictions=dict(bdev); proofs={}
    for name in ('ROOT',*prior.CONFIG):
        model=saved['models'][name]
        if name=='ROOT': Xc=Xd=None
        else:
            variant,joint=prior.CONFIG[name]
            Xf,defs=prior.independent_features(data,ta,words,variant,cb); Xv,_=prior.independent_features(data,vra,words,variant,cb)
            assert defs==saved['definitions'][name]; candidates=prior.registered(defs,variant,joint)
            assert len(candidates)==saved['scans'][name]['candidate_count']
            proofs[name]=audit_selection(Xf,Xv,candidates,Lf,Lv,root,model,saved['scans'][name]['scores']); del Xf,Xv
            Xg,_=prior.independent_features(data,ga,words,variant,cb)
            if model['features'] is not None:
                k=np.argmax(summarize_grid(Lg,code(Xg,model['features'])),axis=2)[:,model['query']].tolist()
                assert k==model['theta_indices']
            del Xg
            Xc,_=prior.independent_features(data,ca,words,variant,cb); Xd,_=prior.independent_features(data,da,words,variant,cb)
        if model['features'] is None:
            query=root['query']; k=int(np.argmax(Lg[:,query,:].sum(axis=0))) if query is not None else 0
            assert model['query']==query and model['theta_indices']==[k]*4
        cr=ratio(model,Xc,bc,tc); dr=ratio(model,Xd,bd,td); q=data['q'][ca]
        evidence=np.asarray([np.log2(cr[q==i]).sum() for i in range(5)]); gamma=1/(1+np.exp2(np.clip(10-evidence,-1023,1023)))
        assert np.allclose(evidence,result['gate'][name]['evidence_bits'],atol=1e-7,rtol=0)
        assert np.allclose(gamma,result['gate'][name]['gamma'],atol=1e-9,rtol=0)
        raw=bdev['RECENT'].copy(); raw[pd]*=dr; assert abs((-np.log2(raw)).mean()-result['raw_bpc'][name])<1e-10
        final=bdev['RECENT'].copy(); final[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*dr; predictions[name]=final
        if name=='TRUE_JOINT':
            Xs,_=prior.independent_features(data,da,words,variant,cb,True); sb,st,_=relation(data,da,words,cb,bits,tables,True)
            swapped=bdev['RECENT'].copy(); swapped[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*ratio(model,Xs,sb,st); predictions['SWAP']=swapped
        elif name=='UNDIR_JOINT':
            Xs,_=prior.independent_features(data,da,words,variant,cb,True); assert np.array_equal(Xs,Xd)
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])])
    newids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    expected_counts=dict(grow_symbols=len(g),inner_fit_symbols=len(tr),inner_select_symbols=len(va),inner_fit_active=len(ta),inner_select_active=len(vra),dev_symbols=len(dev),dev_documents=len(set(data['doc'][dev])),dev_author_keys=2,new_word_positions=int(novel.sum()),new_word_documents=len(set(data['doc'][dev][novel])),new_word_values=len(newids),new_word_nonempty_positions=int((novel&(data['q'][dev]>0)).sum()))
    assert result['counts']==expected_counts
    losses={k:-np.log2(p) for k,p in predictions.items()}; metrics={}
    for name,v in losses.items():
        q=data['q'][dev]; metrics[name]=dict(bpc=float(v.mean()),bits=float(v.sum()),active_bits_per_position=float(v[q>=0].mean()),nonempty_bits_per_position=float(v[q>0].mean()),new_word_bits_per_position=float(v[novel].mean()),new_word_nonempty_bits_per_position=float(v[novel&(q>0)].mean()))
        assert all(abs(value-result['metrics'][name][key])<1e-7 for key,value in metrics[name].items())
    baseline_names=('BASE','RECENT','PAIR','ROOT','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT'); best=min(baseline_names,key=lambda k:metrics[k]['bpc'])
    docs=[]
    for di in sorted(set(data['doc'][dev])):
        mask=data['doc'][dev]==di; docs.append(dict(doc_index=int(di),n=int(mask.sum()),bits={k:float(v[mask].sum()) for k,v in losses.items()}))
    for actual,expected in zip(docs,result['documents']):
        assert actual['doc_index']==expected['doc_index'] and actual['n']==expected['n']
        assert all(abs(v-expected['bits'][k])<1e-7 for k,v in actual['bits'].items())
    ns=np.asarray([d['n'] for d in docs]); delta=np.asarray([d['bits'][best]-d['bits']['TRUE_JOINT'] for d in docs]); rng=np.random.default_rng(3101); samples=[]
    for _ in range(1000):
        ix=rng.integers(0,len(docs),len(docs)); samples.append(delta[ix].sum()/ns[ix].sum())
    ci=dict(lower=float(np.quantile(samples,.025)),upper=float(np.quantile(samples,.975)),positive_documents=int((delta>0).sum()),negative_documents=int((delta<0).sum()),comparator=best)
    assert ci['comparator']==result['document_ci']['comparator'] and all(abs(ci[k]-result['document_ci'][k])<1e-9 for k in ('lower','upper','positive_documents','negative_documents'))
    gains={k:metrics[k]['bpc']-metrics['TRUE_JOINT']['bpc'] for k in (*baseline_names,'TRUE_SINGLE','SHUFFLE_JOINT','TOKEN_JOINT','JAMO_JOINT','SWAP')}; layers={k:metrics['CURRENT_JOINT'][k]-metrics['TRUE_JOINT'][k] for k in ('nonempty_bits_per_position','new_word_bits_per_position')}
    passed=gains[best]>=.002 and ci['lower']>0 and gains['TRUE_SINGLE']>=.002 and all(v>=.005 for v in layers.values()) and all(gains[k]>=.002 for k in ('SHUFFLE_JOINT','TOKEN_JOINT','SWAP'))
    signal=saved['models']['TRUE_JOINT']['features'] is not None and any(gains[k]>0 for k in ('CURRENT_JOINT','ROOT','RECENT'))
    input_pass=expected_counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and expected_counts['new_word_documents']>=8 and len(newids)>=20 and expected_counts['new_word_nonempty_positions']>=200
    status='INCONCLUSIVE_INPUT_SAMPLE' if not input_pass else 'RELATION_RESIDUAL_SIGNAL_EXPLORATORY' if passed else 'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE'
    assert status==result['status'] and passed==result['quality_gates']['all_gates_pass'] and input_pass==result['input_pass']
    norm=normalization(data,[int(ca[0]),int(ca[-1]),int(da[0]),int(da[-1])],tables,cb,bits)
    report=dict(status='PASS',primitive_residual_and_NULL=primitive,all_registered_selection_scores=proofs,original_probabilities_Counter_projection='PASS',theta_grid_optima='PASS',CAL_DEV_metrics_CI_verdict='PASS',normalization=norm,UNDIR_input_swap_exact=True,output_reference_B_is_directional=True,result_sha256=ref.sha(HERE/'RESULT.json'))
    (HERE/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8'); print(json.dumps(report))


if __name__=='__main__': main()
