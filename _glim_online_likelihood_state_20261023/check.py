import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import time,json,math,hashlib
from pathlib import Path
import numpy as np
from state import distribution,gradient,observe
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
start=time.perf_counter();cpu=time.process_time()
path=ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json'
book=json.loads(path.read_text(encoding='utf-8'))
codes=book['native58'];psi=np.zeros((11173,58))
for i,code in enumerate(codes):
    for bit in range(58):psi[i,bit]=(code>>bit)&1
rng=np.random.default_rng(20261023);base=rng.dirichlet(np.ones(11173));base*=.8;base[-1]+=.2
phi=rng.normal(size=8);w=rng.normal(0,.01,(58,8));target=588
value,g,p=gradient(w,phi,psi,base,target)
maximum=0.;h=1e-5
for row in range(58):
    for col in range(8):
        delta=np.zeros_like(w);delta[row,col]=h
        vp=gradient(w+delta,phi,psi,base,target)[0];vm=gradient(w-delta,phi,psi,base,target)[0]
        maximum=max(maximum,abs((vp-vm)/(2*h)-g[row,col]))
assert maximum<1e-7
z=w@phi
scalar=[]
for code,mass in zip([*codes,None],base):
    energy=0. if code is None else math.fsum(float(z[bit]) for bit in range(58) if code>>bit&1)
    scalar.append(float(mass)*math.exp(energy))
scalar=np.asarray(scalar)/math.fsum(scalar)
scalar_error=float(np.max(np.abs(p-scalar)));assert scalar_error<1e-12
# Non-Han actual output still updates the Han mass via negative expected bits.
_,gother,_=gradient(w,phi,psi,base,11172)
assert np.linalg.norm(gother)>0
new,_,_=observe(w,phi,psi,base,target,.1)
after=gradient(new,phi,psi,base,target)[0];assert after<value
# A new query changes the extra prediction even without a stored query row.
other_phi=phi.copy();other_phi[0]+=1
other=distribution(w,other_phi,psi,base)[0]
query_change=float(np.max(np.abs(other-p)));assert query_change>1e-8
# Every legal target retains positive support, regardless of prior observations.
assert np.all(p>0) and abs(float(p.sum())-1)<1e-12
def replay(tail):
    weights=np.zeros_like(w);trace=[]
    for i,y in enumerate([588,28,0,*tail]):
        x=np.roll(phi,i%8)
        weights,_,prob=observe(weights,x,psi,base,y,.1)
        trace.append(prob.copy())
    return trace
a,b=replay([3,7]),replay([11,43])
assert all(np.array_equal(x,y) for x,y in zip(a[:3],b[:3]))
result={'status':'SYNTHETIC_JOINT_LIKELIHOOD_CHECK_PASS','legal_han_outputs':11172,
        'outside_bucket':1,'gradient_coordinates':464,'gradient_max_error':maximum,
        'independent_scalar_error':scalar_error,'new_query_probability_change':query_change,
        'one_step_fixture_loss_decreased':bool(after<value),'natural_documents':0,
        'whole_rehearsal_complete':False,'wall_seconds':time.perf_counter()-start,
        'cpu_seconds':time.process_time()-cpu,'codec_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
with (HERE/'CHECK.json').open('x',encoding='utf-8') as file:json.dump(result,file,indent=2)
print(json.dumps(result))
