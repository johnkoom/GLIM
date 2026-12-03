import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib,time,math
from collections import defaultdict
from fractions import Fraction
import numpy as np
H=Path(__file__).resolve().parent
for name in ['_glim_raw_field_constraints_20261011','_glim_causal_relation_bank_20261011','_glim_frozen_joint_parent_adapter_20261011','_glim_joint_relation_cell_kernel_20261011']:sys.path.insert(0,str(H.parent/name))
from adapter import FrozenR
from kernel import Partition,EOS
from learning import Objective,BITS
start=json.loads((H/'START.json').read_text())
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
t=time.perf_counter();old=H.parent/'_glim_conditional_fields_b114_20261006'
freeze=json.loads((old/'MODEL_FREEZE.json').read_text())
for name in ['PARENT','CODEC']:assert hashlib.sha256((old/(name+'.json')).read_bytes()).hexdigest()==freeze[name]
book=json.loads((old/'CODEC.json').read_text(encoding='utf-8-sig'))
parent=FrozenR(json.loads((old/'PARENT.json').read_text(encoding='utf-8-sig')),book,H.parent/'_glim_bounded_partition_b111_20261006'/'core.py')
source=[0xAC00+j*588+j*28+j for j in range(4)]
inputs=[([],{source[0]:2,EOS:4,32:2}),(source,{source[0]:24,source[1]:8,0xD7A3:4,EOS:20,32:8})]
native=[];reference=[];reads=[]
def fields(y):
    i=y-0xAC00;return i//588,i//28%21,i%28
def unicode_mask(src,y):
    if not 0xAC00<=y<=0xD7A3:return 0
    out=0;yf=fields(y)
    for d,x in enumerate(reversed(src)):
        xf=fields(x)
        for f in range(3):
            if xf[f]==yf[f]:out|=1<<(d*3+f)
    return out
for src,observations in inputs:
    state=parent.initial()
    for y in src:state=parent.advance(state,chr(y))
    view=parent.view(state);partition=Partition(book,src);read=partition.compile_parent(view);reads.append(read)
    masses={mask:float(p) for mask,p in read.masses.items()};masses[0]+=float(read.tail)
    observed_mask={y:partition.signature(y) for y in observations}
    rp={y:float(view.background+view.extra.get(y,Fraction(0))) for y in observations}
    native.append({'mass':masses,'observations':observations,'observed_mask':observed_mask,'r_probability':rp})
    dm=defaultdict(float);han=[]
    for y in range(0xAC00,0xD7A4):
        probability=float(view.background+view.extra.get(y,Fraction(0)));han.append(probability)
        dm[unicode_mask(src,y)]+=probability
    dm[0]+=1-math.fsum(han)
    um={y:unicode_mask(src,y) for y in observations};assert um==observed_mask
    reference.append({'mass':dict(dm),'observations':observations,'observed_mask':um,'r_probability':rp})
obj=Objective(native);ref=Objective(reference)
fixed=np.array([.25 if k%2==0 else -.25 for k in range(12)])
value,gradient=obj.value_gradient(fixed)
manual=obj.constant+.5*float(fixed@fixed);mg=fixed.copy()
for group,read in zip(native,reads):
    result=read.evaluate(fixed);n=sum(group['observations'].values())
    manual+=n*result['logZ'];mg+=n*np.array(result['expectation'])
    for y,count in group['observations'].items():
        manual-=count*float(fixed@BITS[group['observed_mask'][y]])
        mg-=count*BITS[group['observed_mask'][y]]
assert abs(value-manual)<1e-10 and max(abs(gradient-mg))<1e-10
fit=obj.fit();oracle_fit=ref.fit()
assert fit['optimizer_success'] and oracle_fit['optimizer_success']
assert fit['convex_box_gap_nat']<1e-5 and oracle_fit['convex_box_gap_nat']<1e-5
assert fit['objective']<fit['initial_objective']
coefficient_difference=max(abs(a-b) for a,b in zip(fit['theta'],oracle_fit['theta']))
objective_difference=abs(fit['objective']-oracle_fit['objective'])
assert coefficient_difference<1e-5 and objective_difference<1e-8
result={'verdict':'PASS_FULL_LIKELIHOOD_RELATION_COEFFICIENT_LEARNING_COMPONENT','weighted_math_observations':72,'contexts':2,'fit':fit,'independent_unicode_fit':oracle_fit,'maximum_coefficient_difference':coefficient_difference,'objective_difference':objective_difference,'kernel_objective_difference':abs(value-manual),'kernel_gradient_difference':float(max(abs(gradient-mg))),'theta_actually_learned':True,'relation_language_supplied':True,'natural_raw_documents_read':0,'natural_quality_measured':False,'source_roles_automatically_discovered':False,'native_exclusive_advantage':False,'seconds_child':time.perf_counter()-t}
with (H/'MODEL.json').open('x',encoding='utf-8') as f:json.dump({'theta':fit['theta'],'ridge':1,'bound':2,'parent_freeze':freeze['PARENT'],'context_inputs':inputs},f,ensure_ascii=False,indent=2)
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
