import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json
from pathlib import Path
import numpy as np
import kernel as k
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent));from glim_encoder import encode_syllable
graph=k.Graph(k.Codec(encode_syllable),2,(0,8,4));counts=np.full(11174,float(2**63));rejected=False;minimum=None
try:bound=graph.bind(counts,(.25,.5));minimum=int(bound.counts.min())
except ValueError:rejected=True
out=dict(float_boundary=2**63,correctly_rejected=rejected,converted_minimum=minimum)
(H/'BOUNDARY_BEFORE.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(out)
assert rejected,'Out-of-int64 float accepted; conversion may overflow.'
