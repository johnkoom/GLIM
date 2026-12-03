"""Independent cache probability and actual outside-path audit, synthetic only."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import json,gzip,pickle,time,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from runtime import Stream
from state import distribution
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
start=time.perf_counter();cpu=time.process_time()
book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
with gzip.open(ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/MODEL.bin.gz','rb') as file:saved=pickle.load(file)
text='A!A 가나 A! 가나?'
stream=Stream(book,saved,('NATIVE',),.1,.3);trace=stream.document(text)
from belief import FrozenBelief
reference=FrozenBelief(book,'GLIM',saved,'EXACT_ACTIVE')
_,p0,_=reference.predict([(0,reference.codec.encode(text))])
rows=defaultdict(Counter);global_counts=Counter();past=(None,None);cache_error=0.;prior_error=0.
for t,y in enumerate([*map(ord,text),0x110000]):
    selected=rows.get(past) or global_counts
    expected=float(p0[t]) if not selected else .7*p0[t]+.3*selected[y]/sum(selected.values())
    cache_error=max(cache_error,abs(expected-trace[t]['CACHE']))
    prior_error=max(prior_error,abs(float(p0[t])-trace[t]['BASE']))
    rows[past][y]+=1;global_counts[y]+=1;past=(past[1],y)
assert cache_error<1e-12 and prior_error<1e-12
# Use the production cache-mixed base, with two unequal cached outside counts.
engine=stream.engine;grid,h=engine.full_han();y1,y2=engine.codec.encode('A!')[:-1]
p1=engine.probability(y1)[0];p2=engine.probability(y2)[0]
d1,b1=stream.cache.base(grid,h,y1,p1);d2,b2=stream.cache.base(grid,h,y2,p2)
assert np.array_equal(d1,d2)
base=np.r_[d1,1-float(d1.sum())];f=stream.features['NATIVE']
_,_,logp=distribution(stream.weights['NATIVE'],f.context(stream.past),f.psi,base)
adjusted1=float(np.exp(logp[-1]))*b1/base[-1];adjusted2=float(np.exp(logp[-1]))*b2/base[-1]
ratio_error=abs(adjusted1/adjusted2-b1/b2)
assert ratio_error<1e-12 and abs(b1/b2-p1/p2)>1e-8
result={'status':'SYNTHETIC_PRODUCTION_CACHE_BASE_AUDIT_PASS','events':len(trace),
        'cache_reference_error':cache_error,'prior_reference_error':prior_error,
        'mixed_outside_ratio_error':ratio_error,'natural_documents':0,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu}
with (HERE/'CACHE_BASE_AUDIT.json').open('x',encoding='utf-8') as file:json.dump(result,file,indent=2)
print(json.dumps(result))
