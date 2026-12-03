import hashlib,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
HERE=ROOT/'_glim_bound_transform_20261021';OUT=HERE/'output'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def write(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
start=time.perf_counter();cpu=time.process_time()
c=json.loads((HERE/'CONTRACT.json').read_text());w=json.loads((OUT/'WATCH.json').read_text())
sources={n:sha(HERE/n)==h for n,h in c['sources'].items()}
inputs={n:sha(n)==h for n,h in c['inputs'].items()}
checks={n:sha(HERE/n)==h for n,h in c['preparation_checks'].items()}
assert all(sources.values()) and all(inputs.values()) and all(checks.values())
scratch=OUT/'SCRATCH_NATIVE_1103'
manifest=[{'file':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(scratch.iterdir()) if p.is_file()]
write('CAPPED_SCRATCH_MANIFEST.json',manifest)
results={p.parent.name:json.loads(p.read_text()) for p in OUT.glob('FOLD_*/RESULT.json')}
assert len(results)==8 and w['jobs'][-1]['reason']=='OUTPUT_CAP'
assert not list(OUT.glob('*/MODEL.pkl.gz')) and not list(OUT.glob('EVAL_*/RESULT.json'))
write('STOP_REVIEW.json',{'status':'CAPPED_BEFORE_FIRST_CALL_LEARNER_OR_QUALITY_EVALUATION','completed_processes':9,'attempted_processes':10,'planned_processes_before_audit':34,'sources_unchanged':sources,'inputs_unchanged':inputs,'checks_unchanged':checks,'catalogues':{n:r['discovery'] for n,r in results.items()},'scratch_files':len(manifest),'scratch_bytes':sum(r['bytes'] for r in manifest),'scratch_preserved':True,'no_quality_verdict':True,'natural_probability_audit_executed':False,'administrative_review_wall_seconds':time.perf_counter()-start,'administrative_review_cpu_seconds':time.process_time()-cpu})
write('TOTAL_COST.json',{'campaign_supervised_wall_seconds':w['wall_seconds'],'child_cpu_seconds_lower_bound':w['child_cpu_seconds_lower_bound'],'supervisor_cpu_seconds':w['supervisor_cpu_seconds'],'campaign_cpu_recorded_lower_bound':w['child_cpu_seconds_lower_bound']+w['supervisor_cpu_seconds'],'peak_sampled_aggregate_rss':w['peak_sampled_aggregate_rss'],'initial_check_tool_wall_seconds':[5.5609979,1.6079135,1.7400184],'revised_check_tool_wall_seconds':[2.8464094,1.4078456,1.6493809],'preparation_tool_wall_seconds_sum':sum([5.5609979,1.6079135,1.7400184,2.8464094,1.4078456,1.6493809]),'preparation_internal_cpu_seconds_sum':.109375+.015625+.234375+1.328125+0+.1875,'unmeasured':['source preparation and editing','some tool startup and source reads','redteam and Lumi reasoning','earlier control training and data preparation amortization'],'not_exact_total':True,'postcap_administrative_review_separate':'STOP_REVIEW.json','models_completed':0,'quality_evaluations':0})
print(json.dumps({'status':'STOP_REVIEW_RECORDED','scratch_files':len(manifest),'scratch_bytes':sum(r['bytes'] for r in manifest),'sources_inputs_checks_unchanged':True}))
