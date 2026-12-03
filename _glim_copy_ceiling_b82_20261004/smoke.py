import core as b
import numpy as np
b.verify()
p=np.array([[.4,.3,.3,0,0,0,0,0,0],[.4,.3,.3,0,0,0,0,0,0]]);T=np.array([[.1,1,1,0,0,0,0,0,0],[.2,0,0,0,0,0,0,0,0]]);L=np.full(T.shape,-np.inf);np.log(T,out=L,where=T>0)
a=np.zeros((2,8),bool);a[:,1]=True;ll,root=b.ceiling(p,L,a)
assert np.allclose(ll,root) # Duplicate correct outputs are not gains to add.
p[0,2]=.1;p[0,1]=.5
ll,root=b.ceiling(p,L,a);assert np.allclose(ll,root)
row=dict(query_words=['가다','나다',None],query_chunks=[4,3,-1],source_chunks=[4,3,1],source_words=['가다','나다','마라'])
time,readers=b.temporal([row]);assert readers[0] and time.tolist()==[[False,True,True,False,False,False,False,False]]
row2=dict(query_words=['A','','B'],query_chunks=[7,6,5],source_chunks=[4],source_words=['가다'])
time,readers=b.temporal([row2]);assert not readers[0] and not time.any()
# A mixture cannot exceed its largest corner; target-wise max is not normalized.
P=np.array([[.9,.1],[.1,.9]]);mixture=np.array([.2,.8])@P;assert np.all(mixture<=P.max(axis=0));assert P.max(axis=0).sum()>1
b.save('SMOKE.json',dict(status='PASS',duplicate_target_no_double_count=True,nearest_source_exclusion=True,nonhan_reader_exclusion=True,convex_corner_bound=True,targetwise_max_not_normalized=True))
print('SMOKE PASS')
