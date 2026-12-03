import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,math
import numpy as np
from certificate import optimum_certificate
b=np.asarray([.001,.03,.2,.5,.6,.75,.92,.999]*40)
for t in (np.zeros_like(b),np.ones_like(b),b,np.tile([0,1,1,0,1,0,0,1],40)):
 v,gain,certificate=optimum_certificate(b,t);grid=np.linspace(-1,1,101);loss=[float(np.sum(t*z-np.log1p(b*math.expm1(z)))/math.log(2)) for z in grid];assert gain>=max(loss)-1e-9 and certificate>=max(loss)-1e-9 and certificate>=gain-1e-12 and certificate-gain<1e-8
print(json.dumps({'status':'PASS','tangent_covers_grid':True,'boundary_and_NULL':True,'optimizer_certificate_gap_lt_1e8':True}))
