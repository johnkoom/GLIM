"""B42 prerequisites before any natural corpus read."""
import json,math
import numpy as np
def check(core):
    source=core.module('b38_source_check',core.ROOT/'_glim_internal_read_b38_20261001/preflight.py').check(core.previous)
    b41=json.loads((core.ROOT/'_glim_joint_forks_b41_20261001/RESULT.json').read_text(encoding='utf8')); assert b41['status']=='PASS_COMPONENT'; codec=core.codec_load(); pool=b41['pool']
    n=20000; X=np.zeros((n,1),dtype=np.uint8); X[10000:,0]=1; infos=[]
    for j in range(2):
        rows=np.concatenate((np.arange(j*5000,(j+1)*5000),np.arange(10000+j*5000,10000+(j+1)*5000)))
        t=np.r_[(np.arange(5000)%100<55),(np.arange(5000)%100<45)].astype(float); b=np.full(10000,.5); infos.append(dict(rows=rows,b=b,t=t,residual=t-b,variance=b*(1-b)))
    R=dict(n=n,info=infos); V=dict(n=8000,info=[]); XV=np.zeros((8000,1),dtype=np.uint8); XV[4000:,0]=1
    for j in range(2):
        rows=np.r_[np.arange(j*2000,(j+1)*2000),np.arange(4000+j*2000,4000+(j+1)*2000)]; t=np.r_[(np.arange(2000)%100<55),(np.arange(2000)%100<45)].astype(float); b=np.full(4000,.5); V['info'].append(dict(rows=rows,b=b,t=t,residual=t-b,variance=b*(1-b)))
    # M=1190 is the priced source registry; repeated fixtures retain deterministic order.
    candidates=[(0,)]*1190; root=core.root_choice(R,V); model,scan,ranks=core.select(X,XV,candidates,R,V,root)
    assert root['queries']==[] and model['features']==[0] and model['queries']==[0,1] and model['candidate_index']==0
    assert abs(model['select_gain_bits']-b41['valid']['scores'][-1]['gain_bits'])<1e-8 and abs(model['penalty_bits']-b41['valid']['scores'][-1]['cost_bits'])<1e-12
    full=core.refit(model,X,R,root); ratio=core.log_ratio(full,XV,V); assert abs(ratio.sum()/math.log(2)-model['select_gain_bits'])<1e-8
    for C in (2,3,4):
        assert abs(core.charge(C,1,1190,67390,16)-core.previous.charge(C,1190,67390,16)-1)<1e-12
    # Different Fork supports contain group labels 0,1 and 1,2: union has three groups.
    N=np.array([[512,0],[512,512],[0,512],[0,0]]); G=np.ones((4,2)); H=np.ones((4,2)); G[N==0]=0; H[N==0]=0
    row,coef=core.rank_values(N,G,H,1190,20000,core.subsets(2)); gain=np.sum(G*coef-.5*(H+1)*coef**2,axis=0)/math.log(2)
    assert abs(row[-1]-(gain.sum()-core.charge(3,2,1190,20000,2)))<1e-12
    bad=N.copy(); bad[0,0]=511; br,_=core.rank_values(bad,G,H,1190,20000,core.subsets(2)); assert np.isnan(br[0]) and np.isnan(br[-1])
    null=dict(n=n,info=[]); nv=dict(n=8000,info=[])
    for original,output in ((R,null),(V,nv)):
        for info in original['info']:
            t=(info['rows']%2).astype(float); b=info['b']; output['info'].append(dict(rows=info['rows'],b=b,t=t,residual=t-b,variance=b*(1-b)))
    nr=core.root_choice(null,nv); nm,_,_=core.select(X,XV,[(0,)],null,nv,nr); assert nm is None and nr['queries']==[]
    known=dict(n=n,info=[])
    for info in R['info']:
        b=np.where(X[info['rows'],0]==0,.55,.45); t=info['t']; known['info'].append(dict(rows=info['rows'],b=b,t=t,residual=t-b,variance=b*(1-b)))
    kr=core.root_choice(known,V); km,_,_=core.select(X,XV,[(0,)],known,V,kr); assert km is None
    parent=np.ones(11172)/11172; nested={0:.1,pool[0]:.2,pool[1]:-.3}; q,_,_=codec.read(parent,nested); path=np.zeros(11172)
    for ni,v in nested.items():
        lo,hi,mid=map(int,codec.nodes[ni,:3]); b=parent[codec.order[mid:hi]].sum()/parent[codec.order[lo:hi]].sum(); norm=math.log1p(b*math.expm1(v)); path[codec.order[lo:mid]]-=norm; path[codec.order[mid:hi]]+=v-norm
    error=float(np.max(np.abs(np.log(q/parent)-path))); assert error<1e-12 and np.all(q>0) and abs(q.sum()-1)<1e-12
    chunks=[]
    for lo,hi in ((0,10000),(10000,20000)):
        info=[]
        for s in R['info']:
            keep=(s['rows']>=lo)&(s['rows']<hi); info.append({k:v[keep]-lo if k=='rows' else v[keep] for k,v in s.items()})
        chunks.append(core.previous.moments(dict(n=hi-lo,info=info),X[lo:hi,0]))
    actual=core.previous.moments(R,X[:,0]); assert all(np.allclose(v,sum(c[k] for c in chunks),atol=1e-8,rtol=0) for k,v in enumerate(actual))
    return dict(status='PASS',source=source,distributed_joint_selected=True,single_cost_original_plus_flag=True,absent_union_charged=True,min512_preserved=True,NULL_and_known_rejected=True,nested_joint_logsum_error=error,fixed_parent_compose=True)
