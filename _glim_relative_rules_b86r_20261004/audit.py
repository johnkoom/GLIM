import core as k
import numpy as np,math
k.verify();parent=k.read(k.B85/'MODEL.json');new=k.read(k.H/'MODEL.json');result=k.read(k.H/'RESULT.json')
assert k.sha(k.H/'MODEL.json')==k.read(k.H/'TRAIN_FREEZE.json')['MODEL_sha256']
split=k.read(k.B85/'FIT_SPLIT.json');records=k.read(k.old.B77/'TRAIN_RECORDS.json');fit=[records[i] for i in split['FIT_indices']]
ca=k.old.cache(fit,parent['base'],parent['vocab']);b,a,v,pri=k.sources(parent,fit);gs=k.groups(parent,b,a,v,new['shuffled_context'])
finite_errors=[];station=[]
for arm in k.ARMS:
    theta=np.asarray(new['theta'][arm]);G=k.COUNTS[arm];D=theta.shape[1]+1;cc=k.old.subset(ca,v);pp=pri[v];g=gs[arm]
    _,grad=k.objective(theta.ravel(),g,pp,cc,G,0 if arm=='NONE_MASS' else 4)
    if arm=='NONE_MASS':grad=grad.reshape(G,D-1).sum(axis=1)+4*theta[:,0]
    assert np.max(np.abs(grad))<=.00100001;station.append(dict(arm=arm,max_abs_gradient=float(np.max(np.abs(grad)))))
    # Direct finite difference of the actual overlapping-emission objective.
    if arm=='JOINT':
        tiny=np.arange(min(24,len(g)));tc=k.old.subset(cc,tiny);tpp=pp[tiny];tg=g[tiny];point=theta.ravel().copy();_,analytic=k.objective(point,tg,tpp,tc,G)
        for j in [0,1,127,128,257,len(point)-1]:
            hi=point.copy();lo=point.copy();hi[j]+=1e-5;lo[j]-=1e-5
            fd=(k.objective(hi,tg,tpp,tc,G)[0]-k.objective(lo,tg,tpp,tc,G)[0])/2e-5
            error=float(abs(fd-analytic[j]));assert error<1e-5;finite_errors.append(error)
mass_error=0.;replay_error=0.
for name,rows in [('HIDDEN',[records[i] for i in split['HIDDEN_indices']]),('EVAL',k.read(k.old.B77/'EVAL_RECORDS.json'))]:
    pred,valid=k.predict(parent,new,rows);_,_,_,pri=k.sources(parent,rows);b,a,_,_=k.sources(parent,rows);groups=k.groups(parent,b,a,valid,new['shuffled_context']);cc=k.old.cache(rows,parent['base'],parent['vocab'])
    # Independent scalar normalization/emission formula at fixed sampled rows.
    points=np.flatnonzero(valid)[::max(1,int(valid.sum())//16)]
    for arm in k.ARMS:
        t=np.asarray(new['theta'][arm]);normal=k.action_weights(t,groups[arm],pri[valid]);mass_error=max(mass_error,float(np.max(abs(normal.sum(axis=1)-1))))
        assert np.max(abs(normal.sum(axis=1)-1))<1e-12
        position={int(i):j for j,i in enumerate(np.flatnonzero(valid))}
        for i in points:
            j=position[int(i)];g=int(groups[arm][j]);weights=[float(pri[i,x])*math.exp(0. if x==0 else float(t[g,x-1])) for x in range(len(pri[i]))];Z=sum(weights)
            p=weights[0]/Z*math.exp(cc['lp0'][i]);cat=int(cc['cat'][i])
            if cat:p+=weights[cat]/Z*math.exp(cc['lb'][i])
            err=abs(math.log(p)-pred[arm][i]);assert err<1e-12
    with np.load(k.H/'LOG_PROBABILITIES.npz') as saved:
        for arm,lp in pred.items():
            err=float(np.max(abs(lp-saved[name+'_'+arm])));replay_error=max(replay_error,err);assert err<1e-12
    names=('JOINT','REF_SOURCE_EXACT')+k.ARMS[1:];docs=sorted({int(r['doc']) for r in rows});d=np.array([r['doc'] for r in rows]);N=sum(len(r['w'])+1 for r in rows);per=[]
    for arm in names:
        gain=(pred[arm]-pred['REF_SOURCE_EXACT'])/math.log(2);s=result['scores'][name][arm]
        assert abs(s['loss_bits']+pred[arm].sum()/math.log(2))<1e-8
        assert abs(s['eligible_gain_bits_vs_REF']-gain[valid].sum())<1e-8
        assert abs(s['fallback_gain_bits_vs_REF'])<1e-10
        assert abs(s['BPC']-s['loss_bits']/N)<1e-12
        per.append([gain[d==doc].sum() for doc in docs])
    ix=np.random.default_rng(8603 if name=='HIDDEN' else 8604).integers(0,len(docs),(2000,len(docs)));boot=np.asarray(per)[:,ix].sum(axis=2);ci=np.quantile(boot[0]-boot[1:].max(axis=0),[.025,.975]);assert np.max(abs(ci-result['strongest_control_doc_CI_bits'][name]))<1e-8
k.write('AUDIT.json',dict(status='PASS',source_parent_reproduced=True,actual_objective_gradient_max_error=max(finite_errors),local_stationarity=station,
    action_normalization_max_error=mass_error,frozen_prediction_replay_max_error=replay_error,independent_scalar_normalizer_and_emission=True,
    unchanged_B85_legal_component_contract=True,all_word_boundary_scores_and_doc_CIs=True,no_global_optimum_claim=True))
print('AUDIT PASS')
