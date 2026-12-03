import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
s=importlib.util.spec_from_file_location('b43_scalar_optimizer',Path(__file__).resolve().parent.parent/'_glim_oracle_ceiling_b43_20261001/bound.py');b43=importlib.util.module_from_spec(s);s.loader.exec_module(b43)

def optimum_certificate(b,t):
 v,gain=b43.oracle(b,t)
 if len(b)==0:return v,gain,gain
 mult=math.exp(v);derivative=float(np.sum(t-b*mult/(1-b+b*mult)))
 extra=max(derivative*(-1-v),derivative*(1-v),0)/math.log(2)
 return v,gain,gain+extra
