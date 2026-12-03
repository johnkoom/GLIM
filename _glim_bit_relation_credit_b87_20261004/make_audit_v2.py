"""Generate independent, vectorized selector verification within original audit cap."""
from pathlib import Path
h=Path(__file__).resolve().parent
source=(h/'audit.py').read_text(encoding='utf8')
start=source.index("for arm,sel in model['selection'].items():")
end=source.index("for arm,m in model['models'].items():",start)
replacement='''for arm,sel in model['selection'].items():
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
'''
source=source[:start]+replacement+source[end:]
old="p=w[0]/Z*math.exp(ca['lp0'][i]);cat=int(ca['cat'][i])\n            if cat:p+=w[cat]/Z*math.exp(ca['lb'][i])\n            e=abs(math.log(p)-pred[arm][i])"
new="logp=math.log(w[0]/Z)+float(ca['lp0'][i]);cat=int(ca['cat'][i])\n            if cat:\n                other=math.log(w[cat]/Z)+float(ca['lb'][i]);hi=max(logp,other);lo=min(logp,other);logp=hi+math.log1p(math.exp(lo-hi))\n            e=abs(logp-pred[arm][i])"
assert source.count(old)==1;source=source.replace(old,new)
source=source.replace("k.verify();parent=", "k.verify();\nfor item in k.read(k.H/'AUDIT_PATCH_LOCK.json')['files']:assert k.sha(item['path'])==item['sha256']\nparent=")
source=source.replace('FIT_selector_replay=True','FIT_all_candidate_scores_independent_matrix_sum=True')
source=source.replace('selected_surrogate_independent_group_sum_max_error','all_candidate_surrogate_independent_group_sum_max_error')
assert not (h/'audit_v2.py').exists();(h/'audit_v2.py').write_text(source,encoding='utf8')
print('AUDIT V2 GENERATED')
