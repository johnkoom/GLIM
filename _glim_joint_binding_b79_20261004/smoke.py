import core as c
import numpy as np
books=c.codebooks();records=[];history=[]
for i,w in enumerate(['가나다','기록','가라다','기록','마나다','조회','가나다']):
    records.append(dict(doc=0,pos=i,w=w,sources=history[-8:][::-1]))
    history.append(w)
other=[dict(r) for r in records];other[4]['w']='마라다';other[5]['sources']=['마라다']+other[5]['sources'][1:];other[6]['sources']=['조회','마라다']+other[6]['sources'][2:];other[6]['w']='가라다'
trace=c.trace(records);trace2=c.trace(other);M,E=c.matches(trace,books,'TRUE');M2,E2=c.matches(trace2,books,'TRUE');r=c.programmes('TRUE').index((1,2,2,1));ia=trace[-1]['source_words'].index('가나다');ib=trace[-1]['source_words'].index('가라다')
assert M[-1,r,ia] and not M[-1,r,ib] and M2[-1,r,ib] and not M2[-1,r,ia]
assert not M[-1,r,trace[-1]['source_words'].index('마나다')]
altered=[dict(x) for x in records];altered[-1]['w']='라라라';assert c.trace(altered)[-1]==trace[-1]
rng=np.random.default_rng(7901);m=rng.integers(0,2,(12,5,8)).astype(bool);p=rng.dirichlet(np.ones(9),12);pi=rng.dirichlet(np.ones(41));T=rng.uniform(.01,1,(12,9))
# Dense latent expert enumeration independently checks joint responsibility.
expert=[(p*T).sum(axis=1)]
for rr in range(5):
    for j in range(8):expert.append(np.where(m[:,rr,j],p[:,0]*T[:,0]+p[:,1:].sum(axis=1)*T[:,j+1],expert[0]))
expert=np.array(expert).T;total=expert@pi;expected=(expert*pi[None,:]/total[:,None]).sum(axis=0)
assert np.allclose(c.counts(pi,m,p,T),expected,rtol=1e-12,atol=1e-12)
assert np.allclose(c.likelihood(pi,m,p,T),total)
theta=c.distribution(pi,m,p);assert np.allclose(theta.sum(axis=1),1) and np.array_equal(theta[:,0],p[:,0])
T[:,1:]=0;assert np.allclose(c.likelihood(pi,m,p,T),(p*T).sum(axis=1))
S=c.swap_eligible(M,E);assert np.array_equal(S.sum(axis=2),M.sum(axis=2))
c.save('SMOKE.json',dict(status='PASS',representation_counterexample=True,reader_self_excluded=True,current_target_not_read=True,joint_responsibility_dense=True,constant_negative_objective=True,COPY_mass_preserved=True,eligible_swap_preserved=True))
print('SMOKE PASS')
