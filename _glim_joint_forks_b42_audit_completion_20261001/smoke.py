import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
from itertools import combinations
import numpy as np
from vector_checks import joint_scores
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('independent_reference',H.parent/'_glim_joint_forks_b42_20261001/audit.py'); a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
N=np.asarray([[600,800,0,512,0,511],[600,0,750,512,800,600],[0,800,750,0,800,0],[0,0,0,0,800,0]],dtype=np.int64)
gains=np.asarray([2.1,-4.3,15.7,48.2,-1.4,22.1]);M=1190;allN=67390;Q=6;root=1.7
values,valid,costs=joint_scores(N,gains,M,allN,Q,root,a.cost)
for index,(i,j) in enumerate(combinations(range(Q),2)):
    ok=all(len(np.flatnonzero(N[:,q]))>=2 and np.min(N[np.flatnonzero(N[:,q]),q])>=512 for q in (i,j))
    assert valid[index]==ok
    if not ok: assert math.isnan(values[index]);continue
    C=len(set(np.flatnonzero(N[:,i]))|set(np.flatnonzero(N[:,j])))
    expected=gains[i]+gains[j]-root-a.cost(C,2,M,allN,Q)
    assert abs(expected-values[index])<1e-12 and abs(costs[index]-a.cost(C,2,M,allN,Q))<1e-12
assert np.isnan(values[-1]) and {int(v) for v in (N!=0).sum(axis=0)}=={2,3}
print(json.dumps({'status':'PASS','loop_vs_vectorized':True,'union_C2_C3_C4':True,'min511_rejected':True,'NULL_invalid_nan':True}))
