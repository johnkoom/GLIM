import core as c
import math,json
import numpy as np
lock=c.read(c.H/'POST_LOCK.json')
for n,v in lock['files'].items():assert c.sha(c.H/n)==v
tr=c.read(c.OLD/'TRAIN_RECORDS.json');p=c.common(tr);hit=np.array([any(r['hit']) for r in tr])
with np.load(c.OLD/'TRAIN_L.npz') as z:L=z['L']
T,top=c.scaled(L);base=(p*T).sum(axis=1);baseline=float((top+np.log(base)).sum());table={};traces=c.read(c.H/'FIT_TRACES.json')
with np.load(c.H/'MODELS.npz') as models,np.load(c.H/'TRAIN_MATCHES.npz') as matches:
    for kind in c.KINDS:
        pi=models[kind];M=matches[kind][hit];pp=p[hit];tt=T[hit];b=pp[:,0]*tt[:,0];mass=pp[:,1:].sum(axis=1);root=(pp*tt).sum(axis=1)
        F=np.column_stack([root,np.where(M,(b[:,None]+mass[:,None]*tt[:,1:])[:,None,:],root[:,None,None]).reshape(len(M),-1)])
        prior=np.r_[.5,np.full(len(pi)-1,.5/(len(pi)-1))]
        def objective(w):return float(np.log(F@w).sum()+np.dot(prior,np.log(w)))
        gradient=F.T@(1/(F@pi))+prior/pi;lagrange=float(np.dot(pi,gradient));assert math.isclose(lagrange,len(F)+1,rel_tol=1e-12)
        best=int(gradient.argmax());gap=float(gradient[best]-lagrange);direction=np.eye(1,len(pi),best).ravel()-pi
        probe=objective(pi+.001*direction)-objective(pi)
        original_errors=[];stable_errors=[]
        for index in [0,best,len(pi)-1]:
            d=np.eye(1,len(pi),index).ravel()-pi;original_fd=(objective(pi+1e-7*d)-objective(pi-1e-7*d))/2e-7;original_errors.append(float(abs(original_fd-np.dot(gradient,d))))
            nonzero=d!=0;eps=min(1e-7,1e-5*float(np.min(pi[nonzero]/np.abs(d[nonzero]))));fdirection=F@d;current=F@pi
            fd=float((np.log1p(2*eps*fdirection/(current-eps*fdirection)).sum()+np.dot(prior,np.log1p(2*eps*d/(pi-eps*d))))/(2*eps));stable_errors.append(float(abs(fd-np.dot(gradient,d))))
            assert stable_errors[-1]<1e-5
        trainll=float((top[hit]+np.log(F@pi)).sum()+(top[~hit]+np.log(base[~hit])).sum())
        assert math.isclose(trainll+np.dot(prior,np.log(pi)),traces[kind][-1]['objective'],rel_tol=1e-12,abs_tol=1e-7)
        table[kind]=dict(TRAIN_gain_bits_vs_COUNT=(trainll-baseline)/math.log(2),TRAIN_regularized_simplex_tangent_gap_nats=gap,TRAIN_fixed_step_improvement_nats=probe,max_gradient_expert_index=best,last_EM_objective_gain_nats=traces[kind][-1]['objective']-traces[kind][-1]['previous_objective'],original_FD_max_error=max(original_errors),stable_FD_max_error=max(stable_errors))
c.save('POST_FIT.json',dict(status='PASS',models_unchanged=True,EVAL_not_used=True,gradient_FD_checks=18,scores=table,scope='frozen TRAIN concave optimization diagnostic; not natural gain/model selection/full-program optimality proof'))
print(json.dumps(table))
