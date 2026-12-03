"""Set numeric library threads before first NumPy import; keep V2/V3 evidence."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import runpy
from pathlib import Path
from threadpoolctl import threadpool_info
assert all(e['num_threads']==1 for e in threadpool_info()),threadpool_info()
runpy.run_path(str(Path(__file__).with_name('profile_v2.py')),init_globals={'np':np})
