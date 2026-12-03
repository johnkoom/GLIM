import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,json,hashlib,time
from stream import *
H=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'_glim_stream_quality_audit_20261011'))
from audit import quality,digest
start=json.loads((H/'START.json').read_text(encoding='utf-8-sig'))
for p,d in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text())
ns=definitions(ROOT/'_glim_bounded_partition_b111_20261006'/'core.py',book)
make=lambda texts,offset:[(offset+i,[*(ord(c) for c in text),EOS]) for i,text in enumerate(texts)]
train=make(['가 나 가 나.','기 니 기 니니.','구 누 구 누니.'],0);check=make(['가 나 구 누니.','A\t가 😀.'],100)
t=time.perf_counter()
with (H/'PHASES.jsonl').open('x') as phases,(H/'ITERATIONS.jsonl').open('x') as iterations:
    def phase(row):phases.write(json.dumps({'seconds_since_start':time.perf_counter()-t,**row})+'\n');phases.flush()
    def record(kind,row):iterations.write(json.dumps({'kind':kind,**row})+'\n');iterations.flush()
    def checkpoint(kind,row):
        with (H/f'FIT_{kind}.json').open('x') as f:json.dump(row,f,indent=2)
    bundle=fit_bundle(train,book,ns,phase,record,checkpoint)
    with (H/'BUNDLE.json').open('x') as f:json.dump(bundle,f,indent=2)
    score=score_bundle(check,book,ns,bundle,phase)
    with (H/'SCORES.json').open('x') as f:json.dump(score,f,indent=2)
previous=json.loads((ROOT/'_glim_matched_relation_controls_20261011'/'BUNDLE.json').read_text())
oldscore=bundle_score(check,book,ns,previous)
coefficient=max(abs(a-b) for kind in KINDS for a,b in zip(bundle['fits'][kind]['theta'],previous['fits'][kind]['theta']))
bits=max(abs(a['bits'][kind]-b['bits'][kind]) for a,b in zip(score['rows'],oldscore['rows']) for kind in ('R','FIXED',*KINDS))
reloaded=score_bundle(check,book,ns,json.loads((H/'BUNDLE.json').read_text()))
report=quality(score,check)
result={'verdict':'PASS_INDEXED_OOF_LEARNING_AND_FULL_STREAM_SCORE_COMPONENT','coefficient_difference':coefficient,'maximum_row_bits_difference':bits,'reload_identical':score==reloaded,'quality_gate_unchanged':report['quality_gate']==quality(oldscore,check)['quality_gate'],'quality':report,'bpc':score['bpc'],'fit_count':5,'natural_execution':False,'whole_LM_cost_advantage':False}
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
assert coefficient<1e-9 and bits<1e-9 and score==reloaded and result['quality_gate_unchanged']
assert all(v['optimizer_success'] and v['convex_box_gap_nat']<1e-5 for v in bundle['fits'].values())
print(json.dumps({k:v for k,v in result.items() if k!='quality'}))
