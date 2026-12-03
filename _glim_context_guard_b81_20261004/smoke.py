import core as b
import numpy as np
b.verify();c=b.c
with np.load(b.B79/'CODEBOOK.npz') as z:books={k:z[k] for k in z.files}
words=['가다','나다','가나','','A','다다'];records=[];history=[]
for i,w in enumerate(words):
    records.append(dict(doc=0,pos=i,w=w,sources=history[-8:][::-1]))
    if c.han(w):history.append(w)
reads=c.trace(records);G=b.guard(reads,books,'TRUE')
assert G.tolist()==[8,8,7,6,8,8]
assert np.array_equal(G,b.guard(reads,books,'JAMO'))
assert np.array_equal(G,b.guard(reads,books,'TIME_ONLY'))
mutated=[dict(r) for r in records];mutated[2]['w']='나나'
# Current-target mutation cannot change its pre-target guard.
assert b.guard(c.trace(mutated[:3]),books,'TRUE')[2]==G[2]
F=np.array([[1.,2.,1.],[1.,.5,1.],[1.,1.8,1.]])
a=np.array([.5,.25,.25]);warm=a.copy();trace=[]
old,inverse,cert=b.o.fit(F,a,warm,lambda x:None,available=100)
same,inv,other=b.fit(F,a,warm,trace.append,100,.01)
assert np.array_equal(old,same) and np.array_equal(inverse,inv)
fine,inv,finecert=b.fit(F,a,warm,lambda x:None,100,.01/9)
assert finecert['certified'] and finecert['gap_nats']<=.01/9
reused,inv,reusecert=b.fit(F,a,fine,lambda x:None,100,.01/9)
assert np.array_equal(reused,fine) and reusecert['updates']==0 and reusecert['certified_checkpoint_reused']
zero,inv,zc=b.fit(np.empty((0,3)),a,warm,lambda x:None,100,.01/9)
assert np.allclose(zero,a) and zc['positive_rows']==0 and zc['updates']==0
empty=b.expert_matrix(np.empty((0,189,8),bool),np.empty((0,9)),np.empty((0,9)))
assert empty.shape==(0,1513)
aa=b.prior_for('TRUE',1513);zero_full,inv,zc=b.fit(empty,aa,aa,lambda x:None,100,.01/9)
assert np.allclose(zero_full,aa) and zc['certified'] and zc['updates']==0
pooled,inv,pc=b.fit(F,9*a,warm,lambda x:None,100,.01)
g=F.T@(1/(F@pooled))+9*a/pooled
assert pc['certified'] and abs(pc['gap_nats']-(g.max()-pooled@g))<1e-10
# The read path can change which source receives fixed COPY mass by guard.
M=np.ones((2,1,8),bool);p=np.array([[.4]+[.075]*8]*2);model=np.zeros((9,9));model[:,0]=1;model[0]=0;model[0,1]=1;model[7]=0;model[7,2]=1
out=b.distribution(model,M,p,np.array([0,7]));assert np.allclose(out[:,0],.4) and np.isclose(out[0,1],.6) and np.isclose(out[1,2],.6)
b.save('SMOKE.json',dict(status='PASS',guard_values=G.tolist(),pre_target_current_mutation_invariant=True,B80_solver_accuracy_parity=True,zero_cell_prior_optimum=True,pooled_total_prior9=True,conditional_read_preserves_mass=True))
print('SMOKE PASS')
