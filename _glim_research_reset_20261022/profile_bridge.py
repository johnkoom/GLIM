"""Synthetic scale and real frozen-prior API bridge. No natural scoring."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,gzip,pickle,hashlib
from pathlib import Path
import numpy as np
import psutil
from typed_edges import Features,compile_document,objective
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
from belief import FrozenBelief

start=time.perf_counter();cpu=time.process_time()
out=HERE/'BRIDGE_PROFILE.json'
if out.exists():raise RuntimeError('Existing result must be preserved')
book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
prior=ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/MODEL.bin.gz'
with gzip.open(prior,'rb') as file:saved=pickle.load(file)
engine=FrozenBelief(book,'GLIM',saved,'EXACT_ACTIVE')
rng=np.random.default_rng(20261022);rows=[]
for length in (128,512,2048):
    # Deliberately many distinct edges; random text is only a resource stressor.
    alphabet=[chr(0xac00+i) for i in range(64)]+[' ','!','A','中','\n']
    text=''.join(alphabet[int(i)] for i in rng.integers(0,len(alphabet),length))
    feature=Features(book);d=compile_document(text,feature)
    before=time.perf_counter()
    _,p0,_=engine.predict([(length,d['values'])])
    background_seconds=time.perf_counter()-before
    theta=np.zeros(feature.width+1);theta[-1]=-2
    before=time.perf_counter();value,gradient,_=objective(theta,d,p0)
    seconds=time.perf_counter()-before
    assert np.isfinite(value) and np.all(np.isfinite(gradient))
    rows.append({'characters':length,'events':len(p0),'edges':len(d['u']),
                 'background_seconds':background_seconds,'one_loss_gradient_seconds':seconds,
                 'csr_bytes':d['F'].data.nbytes+d['F'].indices.nbytes+d['F'].indptr.nbytes,
                 'rss_after_bytes':psutil.Process().memory_info().rss})
    if time.perf_counter()-start>120:raise RuntimeError('Bridge elapsed budget reached')
result={'status':'SYNTHETIC_REAL_PRIOR_BRIDGE_PASS','rows':rows,
        'prior_sha256':hashlib.sha256(prior.read_bytes()).hexdigest(),
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'natural_documents':0,'quality_comparison':False,
        'note':'O(T*E) all-edge replay remains; synthetic costs are not natural training projections.'}
out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
