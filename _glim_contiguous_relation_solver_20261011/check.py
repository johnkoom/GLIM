import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,time,ast
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'_glim_joint_relation_certified_solver_20261011'))
sys.path.insert(0,str(ROOT/'_glim_joint_relation_learning_core_20261011'))
from contiguous import ContiguousObjective
from solver import CertifiedObjective
start=json.loads((H/'START.json').read_text(encoding='utf-8-sig'))
for p,d in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d
theta=np.array([.25 if k%2==0 else -.25 for k in range(12)])
bench=[];maximum=0.
for n in [32,256,1024]:
    t=time.perf_counter()
    groups=[{'mass':{k:1/125 for k in range(125)},'observations':{row%125:1},'observed_mask':{row%125:row%125},'r_probability':{row%125:1/125}} for row in range(n)]
    group_seconds=time.perf_counter()-t
    objects={};prepare={}
    for kind,cls in [('original',CertifiedObjective),('contiguous',ContiguousObjective)]:
        t=time.perf_counter();objects[kind]=cls(groups);prepare[kind]=time.perf_counter()-t
    for point in [np.zeros(12),theta]:
        a=objects['original'].derivatives(point);b=objects['contiguous'].derivatives(point)
        error=max(float(np.max(np.abs(x-y))) for x,y in zip(a,b));maximum=max(maximum,error)
    timings={kind:[] for kind in objects}
    for repeat in range(3):
        for kind in (['original','contiguous'] if repeat%2==0 else ['contiguous','original']):
            t=time.perf_counter();objects[kind].derivatives(theta);timings[kind].append(time.perf_counter()-t)
    bench.append({'rows':n,'cells':n*125,'group_prepare_seconds':group_seconds,'object_prepare_seconds':prepare,'derivative_seconds':timings,'extra_offsets_bytes':objects['contiguous'].offsets.nbytes})
# Reuse frozen math preparation, stopping before old objective/fit.
source=ROOT/'_glim_joint_relation_learning_core_20261011'/'check.py'
tree=ast.parse(source.read_text(encoding='utf-8'));prefix=[]
for node in tree.body:
    if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='obj' for x in node.targets):break
    prefix.append(node)
assert len(prefix)<len(tree.body)
ns={'__file__':str(H/'check.py'),'__name__':'fixed_math_preparation'}
exec(compile(ast.Module(body=prefix,type_ignores=[]),str(source),'exec'),ns)
fits={}
for kind,cls in [('original',CertifiedObjective),('contiguous',ContiguousObjective)]:
    with (H/f'ITERATIONS_{kind}.jsonl').open('x') as log:
        def record(x):log.write(json.dumps(x)+'\n');log.flush()
        fits[kind]=cls(ns['native']).solve(record)
    with (H/f'FIT_{kind}.json').open('x') as f:json.dump(fits[kind],f,indent=2)
coefficient=max(abs(a-b) for a,b in zip(fits['original']['theta'],fits['contiguous']['theta']))
result={'verdict':'PASS_CONTIGUOUS_SAME_OBJECTIVE_SOLVER_COMPONENT','max_derivative_difference':maximum,
        'max_fit_coefficient_difference':coefficient,'fits':fits,'benchmarks':bench,'parameter_fits':2,
        'natural_quality':False,'whole_LM_cost_advantage':False}
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
assert maximum<1e-10 and coefficient<1e-10
assert all(v['optimizer_success'] and v['convex_box_gap_nat']<1e-5 for v in fits.values())
print(json.dumps({'verdict':result['verdict'],'max_derivative_difference':maximum,'max_fit_coefficient_difference':coefficient,'benchmarks':bench}))
