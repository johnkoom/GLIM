import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import time,json,math,importlib.util
from pathlib import Path
import numpy as np
from programs import COPY,discover,Language,matrix,objective
from pipeline import learn_prior,traces,words,examples,evaluate_trace,original
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
started=time.perf_counter();cpu=time.process_time()
book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
training=[{'pageid':i,'text':name+'는 '+name+'를.\n'} for i,name in enumerate(('가수','다수','마수'))]
held=[{'pageid':99,'text':'너라는 너라를.\n'}]
saved,fit=learn_prior(training,book,5)
trace,diagnostic=traces(saved,book,held)
from belief import FrozenBelief
codec=FrozenBelief.__init__.__globals__['Codec']('GLIM',book)
catalogue,discovery=discover([(d['pageid'],words({'values':codec.encode(d['text'])})) for d in training])
ids={key:i for i,key in enumerate(sorted({COPY,*catalogue.keys()}))}
language=Language(book,'NATIVE',1103,ids);record=examples(trace[0],catalogue)
data=matrix(record['groups'],language,record['events'],record['constant_bits'])
theta=np.zeros(language.parameters+1);theta[-1]=math.log(.05/.95)
loss,gradient=objective(theta,data,.00001)
model={'theta':theta,'lambda':.05,'null':False}
ps,counts=evaluate_trace(trace[0],catalogue,language,model)
error=abs(float(-np.log2(ps).sum())-loss*record['events'])
assert error<1e-9 and counts['noncopy_only_hit_segments']>=1
old=original();ns=old.namespace(book,'JAMO');raw=[(99,[*map(ord,held[0]['text']),0x110000])]
direct=old.DirectCodec(book,'JAMO');prepared=old.records(raw,saved['parent'],saved['relations'],direct,ns)
compiled=old.compile_set(prepared,'JAMO','SPARSE',book,old.FieldPlan(book))
spec=importlib.util.spec_from_file_location('prior_dense_reference',ROOT/'_glim_sparse_belief_20261020/check_v2.py')
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
expected,bits,removed=reference.dense_reference(compiled,saved['theta'],0)
prior_error=float(np.max(abs(np.asarray(expected)-trace[0]['p0'])));assert prior_error<1e-12
parent=old.records.__globals__['ParentMarginals'](saved['parent'],ns,direct)
state=(0x110001,0x110001,(),());mass_error=0.
for y,h in zip(raw[0][1],trace[0]['h']):
    mass_error=max(mass_error,abs(h-parent.evaluate(state,0xac00)[1]));state=ns['advance'](state,y)
assert mass_error<1e-12
# Every source route must have the same full legal Han mass used by the boundary emitter.
legal=old.records.__globals__['LegalRoutes'](direct,saved['relations'])
state=(0x110001,0x110001,(),());total=np.zeros(29);h=parent.evaluate(state,0xac00)[1]
for y in range(0xac00,0xd7a4):total+=legal.evaluate(y,parent.evaluate(state,y))
route_error=float(np.max(abs(total-h)));assert route_error<1e-10
result={'status':'PASS_SYNTHETIC_PRIOR_BINDING_LOSS_AND_BOUNDARY_PIPELINE','prior_probability_error':prior_error,'han_mass_error':mass_error,'all29_routes_han_mass_error':route_error,'whole_word_vs_character_bits_error':error,'noncopy_only_hit_segments':counts['noncopy_only_hit_segments'],'prior_fit':fit,'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu}
with (HERE/'CHECK_PIPELINE.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
