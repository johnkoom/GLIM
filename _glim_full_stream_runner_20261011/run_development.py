import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib,time,argparse,math
H=Path(__file__).resolve().parent;ROOT=H.parent
for name in ['_glim_contiguous_relation_solver_20261011','_glim_stream_quality_audit_20261011']:
    sys.path.insert(0,str(ROOT/name))
from stream_binding import accelerated_bundle_fit,controls
from audit import digest,verify_freeze,quality
parser=argparse.ArgumentParser()
parser.add_argument('--mode',choices=['synthetic','development'],default='synthetic')
parser.add_argument('--output',default=str(H))
parser.add_argument('--approved-development',action='store_true')
args=parser.parse_args();out=Path(args.output)
if args.mode=='development' and not args.approved_development:raise SystemExit('Development execution requires separate user authorization; not run by synthetic contract')
start=json.loads((out/'START.json').read_text(encoding='utf-8-sig'))
for p,d in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d
phases={};started=time.perf_counter()
def timed(name,fn):
    t=time.perf_counter();v=fn();phases[name]=time.perf_counter()-t;return v
def inputs():
    if args.mode=='synthetic':
        make=lambda texts,offset:[(offset+i,[*(ord(c) for c in text),controls.EOS]) for i,text in enumerate(texts)]
        return make(['가 나 가 나.','기 니 기 니니.','구 누 구 누니.'],0),make(['가 나 구 누니.','A\t가 😀.'],100)
    import numpy as np
    source=ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz'
    if hashlib.sha256(source.read_bytes()).hexdigest()!='6e2d3d4eee6113afc12bc756a5811d3ea2d68f765dee2190d464d2791d7e543f':raise ValueError('natural input hash changed')
    A={0,9,13,24,28,32,38,49,53,69,80,84,88};B={2,11,22,26,30,34,47,51,55,78,82,86,90}
    with np.load(source,allow_pickle=False) as z:
        docs={int(d):list(map(int,z['y'][z['doc']==d])) for d in sorted(A|B)}
    fit=[(d,docs[d]) for d in sorted(A)];check=[(d,docs[d]) for d in sorted(B)]
    if sum(len(ys) for _,ys in fit)!=20694 or sum(len(ys) for _,ys in check)!=24040:raise ValueError('raw event count changed')
    return fit,check
fit,check=timed('input_preparation',inputs)
book=timed('codec_read',lambda:json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text()))
ns=timed('state_definition_load',lambda:controls.definitions(ROOT/'_glim_bounded_partition_b111_20261006'/'core.py',book))
frozen_inputs={'fit':digest(fit),'check':digest(check),'codec':digest(book)}
with (out/'INPUT_FREEZE.json').open('x') as f:json.dump(frozen_inputs,f,indent=2)
checkpoints=[]
with (out/'ITERATIONS.jsonl').open('x') as log:
    def record(kind,state):log.write(json.dumps({'kind':kind,**state})+'\n');log.flush()
    def checkpoint(kind,result):
        checkpoints.append(kind)
        if len(checkpoints)>5:raise ValueError('fit cap exceeded')
        with (out/f'FIT_{kind}.json').open('x') as f:json.dump(result,f,indent=2)
    bundle,_=timed('parent_prepare_grouping_and_five_fits',lambda:accelerated_bundle_fit(fit,book,ns,record,checkpoint))
def write_model():
    with (out/'MODEL.json').open('x') as f:json.dump(bundle,f,indent=2)
timed('model_write',write_model)
freeze={**frozen_inputs,'bundle':digest(bundle)}
with (out/'FREEZE.json').open('x') as f:json.dump(freeze,f,indent=2)
if any(not value['optimizer_success'] or value['convex_box_gap_nat']>=1e-5 for value in bundle['fits'].values()):raise ValueError('optimizer certificate incomplete; FIT diagnostics preserved')
reloaded=timed('model_reload',lambda:json.loads((out/'MODEL.json').read_text()))
timed('freeze_verification',lambda:verify_freeze(reloaded,book,fit,check,freeze))
score=timed('whole_stream_query',lambda:controls.bundle_score(check,book,ns,reloaded))
report=timed('document_quality_audit',lambda:quality(score,check))
with (out/'SCORES.json').open('x') as f:json.dump(score,f,indent=2)
equivalence=max(abs(row['bits']['NATIVE']-row['bits']['JAMO']) for row in score['rows'])
with (out/'EQUIVALENCE.json').open('x') as f:json.dump({'maximum_row_bits_difference':equivalence},f,indent=2)
if equivalence>1e-9:raise ValueError('native/JAMO equivalence mismatch; model and scores preserved')
synthetic_difference=None
if args.mode=='synthetic':
    previous=json.loads((ROOT/'_glim_matched_relation_controls_20261011'/'BUNDLE.json').read_text())
    synthetic_difference=max(abs(a-b) for kind in controls.KINDS for a,b in zip(previous['fits'][kind]['theta'],bundle['fits'][kind]['theta']))
    if synthetic_difference>1e-10:raise ValueError('stream binding coefficient mismatch')
result={'verdict':'PASS_FULL_SYNTHETIC_STREAM_BINDING' if args.mode=='synthetic' else report['verdict'],
        'mode':args.mode,'fit_count':len(checkpoints),'fit_events':bundle['fit_events'],'check_events':score['events'],
        'quality':report,'synthetic_previous_coefficient_difference':synthetic_difference,
        'native_jamo_maximum_row_bits_difference':equivalence,
        'phase_seconds':phases,'seconds_after_imports':time.perf_counter()-started,
        'model_bytes':(out/'MODEL.json').stat().st_size,'score_bytes':(out/'SCORES.json').stat().st_size,
        'cost_scope':'whole child covers imports and preparation/fit/write/reload/query/audit; no comparative optimized representation cost or energy',
        'natural_quality_measured':args.mode=='development','independent_final_evidence':False}
with (out/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k!='quality'}))
