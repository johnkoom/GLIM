import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,time,copy
from audit import *
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'_glim_matched_relation_controls_20261011'))
from controls import bundle_score,restore,count_documents,definitions,EOS
start=json.loads((H/'START.json').read_text(encoding='utf-8-sig'))
for p,d in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d
phases={}
def timed(name,fn):
    t=time.perf_counter();value=fn();phases[name]=time.perf_counter()-t;return value
make=lambda texts,offset:[(offset+i,[*(ord(c) for c in text),EOS]) for i,text in enumerate(texts)]
fit,check=timed('input_preparation',lambda:(make(['가 나 가 나.','기 니 기 니니.','구 누 구 누니.'],0),make(['가 나 구 누니.','A\t가 😀.'],100)))
book=timed('codec_read',lambda:json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text()))
bundle=timed('bundle_read',lambda:json.loads((ROOT/'_glim_matched_relation_controls_20261011'/'BUNDLE.json').read_text()))
ns=timed('state_definition_load',lambda:definitions(ROOT/'_glim_bounded_partition_b111_20261006'/'core.py',book))
def parent_check():assert restore(bundle['base'])['parent']==count_documents(fit,ns)
timed('parent_count_verification',parent_check)
freeze=timed('freeze_hash_preparation',lambda:{'bundle':digest(bundle),'codec':digest(book),'fit':digest(fit),'check':digest(check)})
def save_freeze():
    with (H/'FREEZE.json').open('x') as f:json.dump(freeze,f,indent=2)
    with (H/'MODEL.json').open('x') as f:json.dump(bundle,f,indent=2)
timed('freeze_model_write',save_freeze)
loaded=timed('model_reload',lambda:json.loads((H/'MODEL.json').read_text()))
timed('freeze_verification',lambda:verify_freeze(loaded,book,fit,check,freeze))
score=timed('whole_stream_query',lambda:bundle_score(check,book,ns,loaded))
report=timed('document_quality_audit',lambda:quality(score,check))
negative=0
for mutate in ['drop','target','duplicate']:
    bad=copy.deepcopy(score)
    if mutate=='drop':bad['rows'].pop()
    if mutate=='target':bad['rows'][0]['y']+=1
    if mutate=='duplicate':bad['rows'][1]=copy.deepcopy(bad['rows'][0])
    try:quality(bad,check)
    except ValueError:negative+=1
bad=copy.deepcopy(bundle);bad['fits']['NATIVE']['theta'][0]+=.1
try:verify_freeze(bad,book,fit,check,freeze)
except ValueError:negative+=1
overlap=[(0,check[0][1]),check[1]]
overlap_freeze={**freeze,'check':digest(overlap)}
try:verify_freeze(bundle,book,fit,overlap,overlap_freeze)
except ValueError:negative+=1
artificial={}
for name,native in [('positive',.9),('equal',1.),('negative',1.1)]:
    fake=copy.deepcopy(score)
    for row in fake['rows']:row['bits']={kind:(native if kind=='NATIVE' else 1.) for kind in ('NATIVE',*REFS)}
    artificial[name]=quality(fake,check)['quality_gate']
result={'verdict':'PASS_DOCUMENT_QUALITY_FREEZE_COST_AUDIT_COMPONENT','synthetic_quality':report,
        'negative_checks':negative,'artificial_gates':artificial,'phase_seconds':phases,
        'serialized_model_bytes':(H/'MODEL.json').stat().st_size,'freeze_bytes':(H/'FREEZE.json').stat().st_size,
        'cost_scope':'partial: excludes original learning, imports, optimized execution comparator and energy',
        'parameter_fits':0,'natural_quality':False,'natural_driver_ready':False}
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
assert negative==5 and artificial=={'positive':True,'equal':False,'negative':False}
assert not report['quality_gate']
print(json.dumps(result))
