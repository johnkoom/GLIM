import core as k
import numpy as np,math
k.verify()
# Supplied neutral offsets/roles isolate estimation from role discovery.
base=np.array([[.75,.25],[.25,.75],[.8,.2],[.2,.8]])
rows=[];labels=[];priors=[];group=[];hidden=[]
for source in range(4):
    for context in range(3):
        g=(source//2)*2+(context==1);factor=3 if (source//2==0) != (context==1) else 1/3
        p=base[source,1]*factor/(base[source,0]+base[source,1]*factor)
        counts=[2000-round(2000*p),round(2000*p)]
        for label,n in enumerate(counts):
            rows.extend([(source,context)]*n);labels.extend([label]*n);priors.extend([base[source]]*n);group.extend([g]*n);hidden.extend([source==1 and context==1]*n)
labels=np.array(labels);priors=np.array(priors);group=np.array(group);hidden=np.array(hidden)
# Exact two-action emissions: action0 emits label0, action1 emits label1.
ca=dict(cat=labels,lp0=np.where(labels==0,0.,-np.inf),lb=np.zeros(len(labels)))
fit=~hidden;fc=k.old.subset(ca,fit)
theta,cert=k.fit(group[fit],priors[fit],fc,4)
lp=k.logs(theta,group[hidden],priors[hidden],k.old.subset(ca,hidden))
absolute=np.zeros((4,2))
for g in range(4):
    ns=np.bincount(labels[fit&(group==g)],minlength=2)+.5;absolute[g]=ns/ns.sum()
la=np.log(absolute[group[hidden],labels[hidden]])
lb=np.log(priors[hidden,labels[hidden]])
gain_abs=float((lp-la).sum()/math.log(2));gain_base=float((lp-lb).sum()/math.log(2))
assert gain_abs>0 and gain_base>0
# Actual objective gradient and arbitrary-prior normalization.
tiny=np.arange(20);tc=k.old.subset(ca,tiny);tp=priors[tiny];tg=group[tiny];point=np.array([.17]);v,gr=k.objective(point,tg,tp,tc,1)
eps=1e-5;fd=(k.objective(point+eps,tg,tp,tc,1)[0]-k.objective(point-eps,tg,tp,tc,1)[0])/(2*eps)
assert abs(fd-gr[0])<1e-6
w=k.action_weights(theta,group,priors);assert np.max(np.abs(w.sum(axis=1)-1))<1e-12
k.write('SMOKE.json',dict(status='PASS',given_roles_and_neutral_base=True,hidden_events=int(hidden.sum()),
    gain_bits_vs_absolute_group=gain_abs,gain_bits_vs_BASE=gain_base,certificate=cert,gradient_error=float(abs(fd-gr[0])),
    local_stationarity_only=True,not_natural_or_GLim_ownership=True))
print('SMOKE PASS',gain_abs,gain_base)
