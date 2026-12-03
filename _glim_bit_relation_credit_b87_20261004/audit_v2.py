import core as k
import numpy as np,math
k.verify();
for item in k.read(k.H/'AUDIT_PATCH_LOCK.json')['files']:assert k.sha(item['path'])==item['sha256']
parent=k.read(k.B85/'MODEL.json');model=k.read(k.H/'MODEL.json');result=k.read(k.H/'RESULT.json');books=k.codebooks()
assert k.sha(k.H/'MODEL.json')==k.read(k.H/'TRAIN_FREEZE.json')['MODEL_sha256']
split=k.read(k.B85/'FIT_SPLIT.json');train=k.read(k.old.B77/'TRAIN_RECORDS.json');fit=[train[i] for i in split['FIT_indices']]
active,pri,codes=k.input_state(parent,fit,books);ca=k.old.cache(fit,parent['base'],parent['vocab']);cc=k.old.subset(ca,active);pp=pri[active];xc={f:x[active] for f,x in codes.items()}
docs=sorted({int(r['doc']) for r in fit});dmap={d:i%2 for i,d in enumerate(docs)};fold=np.array([dmap[int(r['doc'])] for r in fit])[active];G,Hh=k.credit(pp,cc)
surrogate_error=0.;gradient_error=0.;certs=[]
for arm,sel in model['selection'].items():
    f,mode=arm.split('_',1)
    source_pool,totalS=k.shortlist(xc,f,0);context_pool,totalC=k.shortlist(xc,f,1)
    assert source_pool==sel['source_shortlist'] and context_pool==sel['context_shortlist']
    assert totalS==sel['unique_source_partitions'] and totalC==sel['unique_context_partitions']
    pool=([[x['descriptor']] for x in source_pool] if mode=='SOURCE' else
          [[x['descriptor']] for x in context_pool] if mode=='CONTEXT' else
          [[s['descriptor'],c['descriptor']] for s in source_pool for c in context_pool])
    computed=[]
    for descriptor in [None]+pool:
        ids,ng=k.route(xc,f,descriptor);ss=[];vv=[];counts=[]
        # Matrix multiplication is an independent group-sum implementation,
        # replacing the training selector's rowwise np.add.at accumulation.
        for half in (0,1):
            take=fold==half;onehot=(np.arange(ng)[:,None]==ids[take][None,:]).astype(float)
            counts.append(onehot.sum(axis=1).astype(int));ss.append(onehot@G[take]);vv.append(onehot@Hh[take])
        if descriptor and min(int(x.min()) for x in counts)<64:continue
        val=0.
        for half in (0,1):
            weight=np.maximum(-1,np.minimum(1,ss[half]/(vv[half]+4)))
            val+=float(np.sum(weight*ss[1-half]-.5*weight*weight*vv[1-half]))
        computed.append(dict(descriptor=descriptor,groups=ng,raw_crossfold_surrogate=val,half_leaf_counts=[x.tolist() for x in counts]))
    assert len(computed)-1==sel['eligible_candidates']
    penalty=math.log(len(computed));assert abs(penalty-sel['search_penalty_nats'])<1e-15
    best=computed[0]
    for i,item in enumerate(computed):
        item['penalized_score']=item['raw_crossfold_surrogate']-(penalty if item['descriptor'] else 0.)
        stored=sel['all_candidate_scores'][i]
        assert item['descriptor']==stored['descriptor'] and item['groups']==stored['groups'] and item['half_leaf_counts']==stored['half_leaf_counts']
        err=abs(item['raw_crossfold_surrogate']-stored['raw_crossfold_surrogate']);surrogate_error=max(surrogate_error,err);assert err<1e-8
        assert abs(item['penalized_score']-stored['penalized_score'])<1e-8
        if round(item['penalized_score'],9)>round(best['penalized_score'],9):best=item
    assert best['descriptor']==sel['selected']['descriptor']
for arm,m in model['models'].items():
    ids,ng=k.route(xc,m['family'],m['descriptor']);kind=m['certificate']['kind'];params=np.asarray(m['free_parameters']);fun=k.centerfun(ids,pp,cc,ng,kind);_,grad=fun(params);err=float(np.max(abs(grad)));assert err<=.00100001;certs.append(dict(arm=arm,max_abs_gradient=err,kind=kind))
    if arm in ('TRUE_PAIR','ADDITIVE_SAME_PAIR','TRUE_MASS'):
        indices=sorted(set([0,min(1,len(params)-1),len(params)-1]))
        for j in indices:
            hi=params.copy();lo=params.copy();hi[j]+=1e-5;lo[j]-=1e-5;fd=(fun(hi)[0]-fun(lo)[0])/2e-5
            e=abs(fd-grad[j]);gradient_error=max(gradient_error,e);assert e<1e-5
replay_error=0.;scalar_error=0.;mass_error=0.
for name,rows in [('HIDDEN',[train[i] for i in split['HIDDEN_indices']]),('EVAL',k.read(k.old.B77/'EVAL_RECORDS.json'))]:
    pred,on,codes,pri=k.predict(parent,model,rows,books);ca=k.old.cache(rows,parent['base'],parent['vocab']);xc={f:x[on] for f,x in codes.items()};indices=np.flatnonzero(on);points=indices[::max(1,len(indices)//16)];lookup={int(i):j for j,i in enumerate(indices)}
    for arm,m in model['models'].items():
        ids,_=k.route(xc,m['family'],m['descriptor']);t=np.asarray(m['theta']);weight=k.basis.action_weights(t,ids,pri[on]);mass_error=max(mass_error,float(np.max(abs(weight.sum(axis=1)-1))));assert mass_error<1e-12
        for i in points:
            g=int(ids[lookup[int(i)]]);w=[float(pri[i,j])*math.exp(0. if j==0 else float(t[g,j-1])) for j in range(pri.shape[1])];Z=sum(w);logp=math.log(w[0]/Z)+float(ca['lp0'][i]);cat=int(ca['cat'][i])
            if cat:
                other=math.log(w[cat]/Z)+float(ca['lb'][i]);hi=max(logp,other);lo=min(logp,other);logp=hi+math.log1p(math.exp(lo-hi))
            e=abs(logp-pred[arm][i]);scalar_error=max(scalar_error,e);assert e<1e-12
    with np.load(k.H/'LOG_PROBABILITIES.npz') as archive:
        for arm,lp in pred.items():e=float(np.max(abs(lp-archive[name+'_'+arm])));replay_error=max(replay_error,e);assert e<1e-12
    ds=sorted({int(r['doc']) for r in rows});d=np.array([r['doc'] for r in rows]);N=sum(len(r['w'])+1 for r in rows);per={}
    fs={k.old.args(r)[1] for r in fit};fc={k.old.args(r)[0] for r in fit};novel=np.array([k.old.args(r)[1] not in fs or k.old.args(r)[0] not in fc for r in rows])&on
    for arm,lp in pred.items():
        s=result['scores'][name][arm];gain=(lp-pred['REF'])/math.log(2);assert abs(s['loss_bits']+lp.sum()/math.log(2))<1e-8;assert abs(s['BPC']-s['loss_bits']/N)<1e-12
        assert abs(s['active_gain_bits_vs_REF']-gain[on].sum())<1e-8;assert abs(s['fallback_gain_bits_vs_REF'])<1e-10;assert abs(s['novel_either_input_gain_bits_vs_REF']-gain[novel].sum())<1e-8
        per[arm]=[gain[d==doc].sum() for doc in ds]
    names=('TRUE_PAIR',)+k.PRIMARY_CONTROLS;ix=np.random.default_rng(8703 if name=='HIDDEN' else 8704).integers(0,len(ds),(2000,len(ds)));boot=np.array([per[x] for x in names])[:,ix].sum(axis=2);ci=np.quantile(boot[0]-boot[1:].max(axis=0),[.025,.975]);assert np.max(abs(ci-result['strongest_control_doc_CI_bits'][name]))<1e-8
k.write('AUDIT.json',dict(status='PASS',FIT_all_candidate_scores_independent_matrix_sum=True,all_candidate_surrogate_independent_group_sum_max_error=surrogate_error,
    final_local_stationarity=certs,actual_wholeword_gradient_finite_difference_max_error=gradient_error,scalar_normalizer_emission_max_error=scalar_error,
    action_mass_max_error=mass_error,frozen_prediction_replay_max_error=replay_error,all_word_boundary_and_novel_input_losses=True,doc_CIs_strongest_reselected=True,
    source_parent_legal_component_contract_inherited=True,not_global_optimum_or_future_partition_equivalence=True))
print('AUDIT PASS')
