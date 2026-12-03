import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json,math
import numpy as np
from bound import curvature,upper,oracle
b=np.asarray([.001,.01,.1,.3,.5,.7,.9,.99,.999]*20);t=np.tile(np.asarray([0.,1.,1.,0.,1.,0.,0.,0.,1.]),20)
checks=[]
for t in (t,1-t,np.zeros_like(t),np.ones_like(t),b):
 G=np.asarray([np.sum(t-b)]);K=np.asarray([curvature(b).sum()]);H=(b*(1-b)).sum();U=float(upper(G,K)[0]);v,gain=oracle(b,t)
 assert K[0]>=H/math.e-1e-12 and gain<=U+1e-9
 grid=np.linspace(-1,1,101); losses=np.asarray([np.sum(t*z-np.log1p(b*math.expm1(z)))/math.log(2) for z in grid])
 assert np.max(losses)<=U+1e-9 and gain>=np.max(losses)-1e-9
 derivative=np.sum(t-b*math.exp(v)/(1-b+b*math.exp(v)))
 assert (v==-1 and derivative<=1e-9) or (v==1 and derivative>=-1e-9) or abs(derivative)<1e-9
 checks.append({'upper':U,'oracle':gain,'theta':v})
assert abs(checks[-1]['upper'])<1e-12 and abs(checks[-1]['oracle'])<1e-9
print(json.dumps({'status':'PASS','global_curvature_and_grid':True,'NULL_zero':True,'oracle_derivative_boundaries':True,'cases':checks}))
