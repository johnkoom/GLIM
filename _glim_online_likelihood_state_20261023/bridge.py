"""Whole-prior synthetic integration; not a natural score or learned eta trial."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys,json,time,gzip,pickle,math
from pathlib import Path
import numpy as np
from state import distribution,observe
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'_glim_distribution_memory_20261021'))
from snapshots import SnapshotEngine
start=time.perf_counter();cpu=time.process_time()
book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
prior=ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/MODEL.bin.gz'
with gzip.open(prior,'rb') as file:saved=pickle.load(file)
engine=SnapshotEngine(book,saved)
psi=np.zeros((11173,58))
for i,code in enumerate(book['native58']):
    for bit in range(58):psi[i,bit]=(code>>bit)&1
def features(values):
    phi=np.zeros(127);phi[-1]=1
    for k,value in enumerate(values):
        for bit in range(58):phi[k*63+bit]=(value>>bit)&1
        category=4 if value==engine.codec.start else 3 if value==engine.codec.eos else value>>58
        phi[k*63+58+category]=1
    return phi
text=' A가 나! 가라 다나 가마 A가?\n힣과 각값🙂'
values=engine.codec.encode(text)
w=np.zeros((58,127));past=[engine.codec.start,engine.codec.start]
prob=[];scalar_error=0.;mass_error=0.;background_error=0.
from collections import Counter
for t,y in enumerate(values):
    grid,h=engine.full_han()  # Independent of the current target's category.
    base=np.r_[grid.ravel(),1-h];assert np.all(base>0)
    original,_,_=engine.probability(y)
    phi=features(past)
    target=engine.ordinal[y] if engine.codec.han(y) else 11172
    p,_,logp=distribution(w,phi,psi,base)
    actual=p[target] if target<11172 else math.exp(logp[-1])*original/base[-1]
    assert 0<actual<=1;prob.append(actual)
    # No adjustment must reproduce actual raw probability, including outside bucket.
    zero,_,_=distribution(np.zeros_like(w),phi,psi,base)
    unadjusted=zero[target] if target<11172 else zero[-1]*original/base[-1]
    background_error=max(background_error,abs(unadjusted-original))
    if t in (0,2):
        # Full joint check deliberately includes a non-Han actual-target position.
        expected=[]
        for code in book['native58']:expected.append(engine.probability(code)[0])
        scalar_error=max(scalar_error,float(np.max(np.abs(np.asarray(expected)-grid.ravel()))))
    mass_error=max(mass_error,abs(float(p.sum())-1))
    w,_,_=observe(w,phi,psi,base,target,.1)
    observed=engine.observe(y);assert abs(observed-original)<1e-15
    past=[past[1],y]
assert scalar_error<1e-12 and mass_error<1e-12 and background_error<1e-12
path=HERE/'SYNTHETIC_STATE.npz'
with path.open('xb') as file:np.savez(file,state=w)
with np.load(path,allow_pickle=False) as file:assert np.array_equal(w,file['state'])
result={'status':'SYNTHETIC_REAL_PRIOR_INTEGRATION_PASS','events':len(values),
        'whole_han_scalar_checks':22344,'whole_han_scalar_error':scalar_error,
        'zero_state_background_error':background_error,'mass_error':mass_error,
        'state_bytes':w.nbytes,'natural_documents':0,'eta_optimized':False,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'whole_rehearsal_complete':False}
with (HERE/'BRIDGE.json').open('x',encoding='utf-8') as file:json.dump(result,file,indent=2)
print(json.dumps(result))
