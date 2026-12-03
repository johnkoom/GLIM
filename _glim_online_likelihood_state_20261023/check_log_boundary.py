"""Changed log-loss boundary only; no natural documents or parameter search."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import time,json,gzip,pickle,math
from pathlib import Path
import numpy as np
from runtime import Stream,MODES
from independent import document
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
start=time.perf_counter();cpu=time.process_time()
book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text())
with gzip.open(ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/MODEL.bin.gz','rb') as f:saved=pickle.load(f)
eta={m:r for m,r in zip(MODES,[.01,.1,1.,.1,.01,1.,.1])};lam=.3088954008395925;text=' A가나 가라 나다! 각값 힣 🙂\n A가!'
t=time.perf_counter();stream=Stream(book,saved,MODES,eta,lam);production_prepare=time.perf_counter()-t
t=time.perf_counter();actual=stream.document(text,log_scores=True);production_stream=time.perf_counter()-t
t=time.perf_counter();expected,weights=document(book,saved,text,MODES,eta,lam,log_scores=True);independent_total=time.perf_counter()-t
error=max(abs(a[m]-b[m]) for a,b in zip(actual,expected) for m in a);assert error<1e-10
weight_error=max(float(np.max(np.abs(stream.weights[m]-weights[m]))) for m in MODES);assert weight_error<1e-10
# Force a representable log probability whose ordinary exp is zero.
stream=Stream(book,saved,('NATIVE',),{'NATIVE':0.},lam)
stream.weights['NATIVE'][:,-1]=100000.
y=stream.engine.codec.encode('!')[0];grid,_=stream.engine.full_han();p0=stream.engine.probability(y)[0]
feature=stream.features['NATIVE'];energy=feature.psi[:-1]@(stream.weights['NATIVE']@feature.context(stream.past))
shift=float(energy.max());z=math.fsum(grid.ravel()*np.exp(energy-shift))+(1-float(grid.sum()))*math.exp(-shift)
expected_log=math.log(p0)-shift-math.log(z)
p=stream.step(y);observed_log=stream.last_log_scores['NATIVE']
assert p['NATIVE']==0. and math.isfinite(observed_log) and math.isclose(observed_log,expected_log,rel_tol=1e-12,abs_tol=1e-10),(p['NATIVE'],observed_log,expected_log)
result={'status':'LOG_LOSS_BOUNDARY_PASS','ordinary_log_probability_error':error,'weight_error':weight_error,
        'forced_underflow_probability':p['NATIVE'],'forced_underflow_log_probability':observed_log,'forced_log_error':abs(observed_log-expected_log),
        'forced_extreme_fixture_tolerance':'abs 1e-10 or relative 1e-12; final natural log audit remains absolute 1e-10',
        'seven_mode_prepare_seconds':production_prepare,'seven_mode_24_event_stream_seconds':production_stream,
        'independent_24_event_prepare_and_stream_seconds':independent_total,
        'natural_documents':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu}
with (HERE/'LOG_BOUNDARY_CHECK.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
