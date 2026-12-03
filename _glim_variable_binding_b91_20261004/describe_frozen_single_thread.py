"""Repeat only the read-only metadata diagnostic with explicit thread=1."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,runpy
from pathlib import Path
H=Path(__file__).resolve().parent
original=(H/'FROZEN_DESCRIPTION_original.json').read_bytes()
runpy.run_path(str(H/'describe_frozen.py'),run_name='__main__')
assert json.loads(original)==json.loads((H/'FROZEN_DESCRIPTION.json').read_bytes())
print('READ_ONLY_DESCRIPTION_IDENTICAL_EXPLICIT_SINGLE_THREAD',flush=True)
