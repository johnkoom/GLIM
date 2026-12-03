import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,json,hashlib,ast,types,time,sys
from stream import *
H=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'_glim_stream_quality_audit_20261011'))
from audit import digest,verify_freeze,quality
p=argparse.ArgumentParser();p.add_argument('--approved-development',action='store_true');p.add_argument('--output',required=True);args=p.parse_args()
if not args.approved_development:raise SystemExit('Separate user approval required; no natural input loaded')
out=Path(args.output);start=json.loads((out/'START.json').read_text())
for path,d in start['files'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==d
tree=ast.parse((ROOT/'_glim_full_stream_runner_20261011'/'run_development.py').read_text(encoding='utf-8-sig'))
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='inputs'];assert len(nodes)==1
loader={'ROOT':ROOT,'args':types.SimpleNamespace(mode='development'),'hashlib':hashlib}
exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen_development_loader','exec'),loader)
began=time.perf_counter()
with (out/'PHASES.jsonl').open('x') as phases,(out/'ITERATIONS.jsonl').open('x') as iterations:
    def phase(row):phases.write(json.dumps({'seconds_since_start':time.perf_counter()-began,**row})+'\n');phases.flush()
    try:
        phase({'stage':'input_load_start'});fit,check=loader['inputs']();phase({'stage':'input_load_done'})
        book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text())
        ns=definitions(ROOT/'_glim_bounded_partition_b111_20261006'/'core.py',book)
        inputs={'fit':digest(fit),'check':digest(check),'codec':digest(book)}
        with (out/'INPUT_FREEZE.json').open('x') as f:json.dump(inputs,f,indent=2)
        fits=[]
        def iteration(kind,row):iterations.write(json.dumps({'kind':kind,**row})+'\n');iterations.flush()
        def checkpoint(kind,row):
            fits.append(kind)
            if len(fits)>5:raise ValueError('fit cap exceeded')
            with (out/f'FIT_{kind}.json').open('x') as f:json.dump(row,f,indent=2)
        bundle=fit_bundle(fit,book,ns,phase,iteration,checkpoint)
        with (out/'MODEL.json').open('x') as f:json.dump(bundle,f,indent=2)
        freeze={**inputs,'bundle':digest(bundle)}
        with (out/'FREEZE.json').open('x') as f:json.dump(freeze,f,indent=2)
        if any(not v['optimizer_success'] or v['convex_box_gap_nat']>=1e-5 for v in bundle['fits'].values()):raise ValueError('fit certification incomplete')
        phase({'stage':'reload_start'});reloaded=json.loads((out/'MODEL.json').read_text())
        verify_freeze(reloaded,book,fit,check,freeze);phase({'stage':'reload_verified'})
        score=score_bundle(check,book,ns,reloaded,phase)
        with (out/'SCORES.json').open('x') as f:json.dump(score,f,indent=2)
        equality=max(abs(r['bits']['NATIVE']-r['bits']['JAMO']) for r in score['rows'])
        with (out/'EQUIVALENCE.json').open('x') as f:json.dump({'maximum_row_bits_difference':equality},f,indent=2)
        if equality>1e-9:raise ValueError('native/JAMO equivalence mismatch')
        report=quality(score,check)
        result={'verdict':report['verdict'],'quality':report,'fit_count':len(fits),'fit_events':bundle['fit_events'],'check_events':score['events'],'bpc':score['bpc'],'native_jamo_row_difference':equality,'seconds_after_imports':time.perf_counter()-began,'natural_quality_measured':True,'independent_final_evidence':False,'whole_LM_cost_advantage':False}
        with (out/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
        phase({'stage':'result_saved','verdict':result['verdict']});print(json.dumps({k:v for k,v in result.items() if k!='quality'}))
    except BaseException as e:
        phase({'stage':'error','type':type(e).__name__,'message':str(e)});raise
