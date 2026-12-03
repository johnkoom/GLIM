import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,hashlib
from controls import *
H=Path(__file__).resolve().parent
start=json.loads((H/'START.json').read_text(encoding='utf-8-sig'))
for p,digest in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text())
ns=definitions(ROOT/'_glim_bounded_partition_b111_20261006'/'core.py',book)
make=lambda texts:[(i,[*(ord(c) for c in s),EOS]) for i,s in enumerate(texts)]
train=make(['가 나 가 나.','기 니 기 니니.','구 누 구 누니.']);check=make(['가 나 구 누니.','A\t가 😀.'])
with (H/'ITERATIONS.jsonl').open('x') as log:
    def record(kind,state):log.write(json.dumps({'kind':kind,**state})+'\n');log.flush()
    def checkpoint(kind,fit):
        with (H/f'FIT_{kind}.json').open('x') as f:json.dump(fit,f,indent=2)
    bundle,rows=bundle_fit(train,book,ns,record,checkpoint)
with (H/'BUNDLE.json').open('x') as f:json.dump(bundle,f,indent=2)
score=bundle_score(check,book,ns,bundle)
reloaded=bundle_score(check,book,ns,json.loads((H/'BUNDLE.json').read_text()))
coefficient_diff=max(abs(a-b) for a,b in zip(bundle['fits']['NATIVE']['theta'],bundle['fits']['JAMO']['theta']))
score_diff=max(abs(r['bits']['NATIVE']-r['bits']['JAMO']) for r in score['rows'])
mask_comparisons=0
for _,_,source,_ in rows:
    a=Partition(book,source);b=JamoPartition(source)
    for y in range(0xAC00,0xD7A4):assert a.signature(y)==b.signature(y);mask_comparisons+=1
result={'verdict':'PASS_MATCHED_OOF_RELATION_CONTROLS_SYNTHETIC_COMPONENT','fit_count':5,'fit_events':len(rows),'check_events':score['events'],
        'gaps':{k:v['convex_box_gap_nat'] for k,v in bundle['fits'].items()},
        'native_jamo_coefficient_difference':coefficient_diff,'native_jamo_score_difference':score_diff,
        'native_jamo_mask_comparisons':mask_comparisons,'reload_identical':score==reloaded,
        'bpc':score['bpc'],'natural_quality':False,'natural_driver_ready':False}
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
assert all(v['optimizer_success'] and v['convex_box_gap_nat']<1e-5 for v in bundle['fits'].values())
assert coefficient_diff<1e-9 and score_diff<1e-9 and score==reloaded
assert all(abs(v)<1e-12 for v in bundle['fits']['LAST']['theta'][3:])
assert all(abs(v)<1e-12 for v in bundle['fits']['HAN']['theta'][1:])
assert sorted(bundle['permutation'])==list(range(11172))
print(json.dumps(result))
