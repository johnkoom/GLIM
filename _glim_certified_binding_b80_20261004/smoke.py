import optim as o
import numpy as np
rng=np.random.default_rng(8001);F=rng.uniform(.01,1,(11,13));F[:,12]=F[:,3];a=rng.uniform(.01,.1,13);x=rng.dirichlet(np.ones(13))
obj,g,gap=o.direct(F,a,x);d,res=o.direction(F,a,x);H=F.T@((1/(F@x)**2)[:,None]*F)+np.diag(a/x**2);v=np.linalg.solve(H,np.ones(13));reference=x-v/v.sum()
assert np.allclose(d,reference,rtol=1e-10,atol=1e-12) and np.allclose(H@x,g) and g@d>0
for k in [0,3,12]:
    direction=np.eye(1,13,k).ravel()-x;eps=1e-7;delta=F@direction;total=F@x
    fd=(np.log1p(2*eps*delta/(total-eps*delta)).sum()+np.dot(a,np.log1p(2*eps*direction/(x-eps*direction))))/(2*eps)
    assert abs(fd-g@direction)<1e-6
pi,inv,cert=o.fit(F,a,x,lambda item:None)
assert cert['certified'] and inv[12]==inv[3] and np.isclose(pi[12]/pi[3],a[12]/a[3])
assert o.direct(F,a,pi)[0]>=obj-1e-9
o.save('SMOKE.json',dict(status='PASS',Woodbury_dense_direction=True,H_times_pi_gradient=True,gradient_FD_checks=3,duplicate_prior_split=True,convergence_certificate=True))
print('SMOKE PASS',cert['gap_nats'])
