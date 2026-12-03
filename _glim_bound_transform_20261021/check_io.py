import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,math,time
from pathlib import Path
import numpy as np
from programs import COPY,Language,propose,matrix,objective
from pipeline import write_shard,read_shard,original
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
started=time.perf_counter();cpu=time.process_time()
book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
encode=lambda text:tuple(book['native58'][ord(ch)-0xac00] for ch in text)
key=(encode('는'),encode('를'));catalogue={key:{'support':3}};rules={COPY:0,key:1}
language=Language(book,'NATIVE',1103,rules);programs=propose([encode('가나는'),encode('다라는')],catalogue)
group={'programs':programs,'target':encode('가나를'),'logbase':-12.,'logboundary':-1.}
data=matrix([group],language,4,0.)
path=HERE/'SYNTHETIC_SHARD.npz';assert not path.exists();write_shard(path,data);restored=read_shard(path)
theta=np.random.default_rng(19).normal(0,.01,language.parameters+1);theta[-1]=-2.
a,ga=objective(theta,data,.00001);b,gb=objective(theta,restored,.00001)
assert abs(a-b)<1e-15 and np.max(abs(ga-gb))<1e-15
empty=matrix([],language,4,12.);loss,g=objective(theta,empty,.00001);assert loss==3 and np.max(abs(g))==0
api=original();assert all(callable(getattr(api,k)) for k in ('count_documents','route_counts','compile_set','fit','objective'))
result={'status':'PASS_DOCUMENT_SHARD_ROUNDTRIP_EMPTY_AND_PRIOR_API','loss_error':abs(a-b),'gradient_error':float(np.max(abs(ga-gb))),'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu}
with (HERE/'CHECK_IO.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
