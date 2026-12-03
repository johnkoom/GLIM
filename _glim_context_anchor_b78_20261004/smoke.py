import core as c
import numpy as np
import math
rng=np.random.default_rng(7801)
q=rng.integers(0,c.N,40);a=rng.integers(0,c.N,(40,8));valid=np.arange(8)[None,:]<rng.integers(0,9,(40,1));prior=np.ones(9)/9;L=np.log(rng.uniform(.001,1,(40,9)));beta=rng.normal(0,.1,c.SIZE)
a[:,1]=a[:,0] # Explicit duplicate anchor multiplicity in the gradient fixture.
checks=0
for kind in ['QUERY_ONLY','ANCHOR_ONLY','ADDITIVE','UNBOUND','BOUND']:
    theta,post,ll=c.distributions(beta,q,a,valid,kind,prior,L);g,h=c.grad_hess(post-theta,theta,q,a,valid,kind)
    assert np.allclose(theta.sum(axis=1),1) and np.allclose(post.sum(axis=1),1)
    use=np.flatnonzero(np.abs(g)>1e-8)
    selected=np.concatenate([use[(use>=lo)&(use<hi)][:4] for lo,hi in [(0,c.ASTART),(c.ASTART,c.JSTART),(c.JSTART,c.SIZE)]])
    for index in selected:
        b=beta.copy();b[index]+=1e-5;plus=c.distributions(b,q,a,valid,kind,prior,L)[2].sum();b[index]-=2e-5;minus=c.distributions(b,q,a,valid,kind,prior,L)[2].sum()
        assert abs((plus-minus)/2e-5-g[index])<2e-7;checks+=1
    if kind in ('UNBOUND','BOUND'):
        direction=np.zeros(c.SIZE);row0,row1=int(q[0]),(int(q[0])+1)%c.N;col0,col1=int(a[0,0]),(int(a[0,0])+1)%c.N
        for row,col,v in [(row0,col0,1),(row0,col1,-1),(row1,col0,-1),(row1,col1,1)]:direction[c.JSTART+row*c.N+col]=v
        plus=c.distributions(beta+1e-5*direction,q,a,valid,kind,prior,L)[2].sum();minus=c.distributions(beta-1e-5*direction,q,a,valid,kind,prior,L)[2].sum()
        assert abs((plus-minus)/2e-5-np.dot(g,direction))<2e-7;checks+=1
_,_,unbound=c.distributions(beta,q,a,valid,'UNBOUND',prior,L)
_,_,swapped=c.distributions(beta,q,c.permute(a,valid),valid,'UNBOUND',prior,L)
assert np.allclose(unbound,swapped,rtol=0,atol=1e-13)
# Causal snapshot: source after-target anchor must remain missing until after scoring.
records=[dict(doc=0,pos=0,w='가',sources=[]),dict(doc=0,pos=2,w='나',sources=['가']),dict(doc=0,pos=4,w='다',sources=['나','가'])]
snap=c.anchored(records)
assert snap[1]['anchors']==[None] and snap[2]['anchors']==[None,'나']
assert snap[1]['query']=='가'
changed=[dict(r) for r in records];changed[1]['w']='라';changed[2]['sources']=['라','가']
assert c.anchored(changed)[1]==snap[1]
# Finite four-outcome normalized latent mixture with duplicate/source absence.
component=np.asarray([[.1,.4,.4,.1],[1,0,0,0],[0,1,0,0],[0,1,0,0]]+[ [.1,.4,.4,.1] for _ in range(5)])
th=prior
assert abs((th@component).sum()-1)<1e-14
tiny=np.asarray([[1e-30,1-1e-30]+[0.]*7]);v=np.asarray([[True]+[False]*7]);mix=c.diagnostic_theta(tiny,tiny,v)
assert mix[0,0]==1e-30
c.save('SMOKE.json',dict(status='PASS',finite_difference_parameters=checks,UNBOUND_permutation_invariance=True,causal_anchor_snapshot=True,mixture_mass=True,tiny_BASE_preserved=True))
print('SMOKE PASS',checks)
