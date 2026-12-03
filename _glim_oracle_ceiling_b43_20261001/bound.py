import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import math
import numpy as np

def curvature(b):
    e=math.e
    low=b/e/(1-b+b/e); high=b*e/(1-b+b*e)
    return np.minimum(low*(1-low),high*(1-high))

def upper(G,K):
    v=np.divide(G,K,out=np.zeros_like(G),where=K>0);v=np.clip(v,-1,1)
    assert np.all((K>0)|(G==0))
    return (G*v-.5*K*v*v)/math.log(2)

def oracle(b,t):
    if len(b)==0:return 0.,0.
    def derivative(v):
        e=math.exp(v);return float(np.sum(t-b*e/(1-b+b*e)))
    if derivative(-1)<=0:v=-1.
    elif derivative(1)>=0:v=1.
    else:
        lo,hi=-1.,1.
        for _ in range(50):
            mid=(lo+hi)/2
            if derivative(mid)>0:lo=mid
            else:hi=mid
        v=(lo+hi)/2
    gain=float(np.sum(t*v-np.log1p(b*math.expm1(v)))/math.log(2))
    return v,gain
