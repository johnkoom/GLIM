from pathlib import Path
import hashlib,json,time
from datetime import datetime
from zoneinfo import ZoneInfo
H=Path(__file__).resolve().parent
previous=H.parent/'_glim_register_support_certificate_20261011'
draft=H.parent/'_glim_factored_register_diagnostic_20261009'
started=time.perf_counter()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not (H/'CLOSURE.json').exists()
first=read(previous/'WATCH.json');last=read(H/'WATCH.json');result=read(H/'RESULT.json')
assert first['reason']=='IMPLEMENTATION_MISMATCH' and last['status']=='COMPLETED'
assert result['memory_fit_calls']==result['first_fit_calls']==result['candidate_search_calls']==0
certificate=read(H/'SUPPORT_CERTIFICATE.json')
assert result['targets_checked']==80 and certificate['maximum_raw_probability_excess']==0
audit=read(previous/'COMPONENT_AUDIT.json')
for key in ('max_probability_error','NONE_first_model_error','CONST_COPY_error','normalization_error'):
    assert audit[key]==0
assert audit['max_credit_error_bits']<=1e-9
for folder in (previous,H):
    for record in read(folder/'START.json')['files']:
        assert digest(Path(record['path']))==record['sha256'],record['path']
manifest=read(previous/'PREPARATION.json')
assert digest(draft/'diagnostic.py')==manifest['source_sha256']
assert digest(draft/'CONTRACT.md')==manifest['draft_contract_sha256']
assert sorted(p.name for p in draft.iterdir())==['CONTRACT.md','diagnostic.py']
goal_sha=digest(H.parent/'GLIM_DEFAULT_GOAL.md')
assert goal_sha=='827ac251b17928ec14df16370f4fb75c34bd30ac83432fe45ca8def35499c221'
total=first['seconds_total']+last['seconds_total']
assert total<20
peak=max(first['combined_peak_sampled_working_set_bytes'],last['combined_peak_sampled_working_set_bytes'])
assert peak<=128*1024**2
decision={'scientific_verdict':result['scientific_verdict'],
    'execution_status':'COMPONENT_PASSED_AND_SUPPORT_CERTIFICATE_COMPLETED_AFTER_CONSTANT_ONLY_REPAIR',
    'old_quality_contract_status':'TERMINATED_PRE_EXECUTION_BY_SUPPORT_PROOF',
    'old_quality_fit_calls':0,'component_credit_calls':4,'count_refits':4,
    'next_candidate':'PERSISTENT_MEMORY_WITH_CROSS_LOCAL_SHARED_RESPONSE',
    'next_candidate_status':'CONTRACT_PREPARED_UNIMPLEMENTED_UNEXECUTED',
    'next_natural_execution_authorized':False,'stage2_completion':False,'goal_complete':False,
    'matched_JAMO_this_bundle':'NOT_EXECUTED_PLACEHOLDER_IGNORED',
    'first_failure_reason':'EXTRACTED_GENERATOR_PRIOR_TAIL_GLOBALS_NOT_BOUND',
    'seconds_watch_cumulative':total,'peak_sampled_combined_working_set_bytes':peak,
    'source_report_redteam_seconds':None,'whole_lm_cost_measured':False,
    'goal_sha256':goal_sha,'old_draft_hashes':manifest}
with (H/'DECISION.json').open('x',encoding='utf-8') as file:json.dump(decision,file,indent=2)
with (H/'CLOSURE_CHECK.json').open('x',encoding='utf-8') as file:
    json.dump({'frozen_start_inputs_unchanged':True,'old_draft_unchanged_and_unexecuted':True,
               'administrative_verification_seconds':time.perf_counter()-started},file,indent=2)
paths=[p for directory in (previous,H) for p in directory.rglob('*') if p.is_file()]
paths.append(H.parent/'GLIM_관계지원상한과_다음후보_2026-10-11.md')
records=[{'path':str(p),'sha256':digest(p),'bytes':p.stat().st_size} for p in sorted(paths)]
assert sum(r['bytes'] for r in records)<8*1024**2
closure={'status':'SUPPORT_CERTIFICATE_BUNDLE_CLOSED',
         'issued_at_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
         'scientific_verdict':result['scientific_verdict'],'files':records}
with (H/'CLOSURE.json').open('x',encoding='utf-8') as file:json.dump(closure,file,indent=2)
assert all(digest(Path(r['path']))==r['sha256'] for r in records)
print(json.dumps({'status':closure['status'],'files':len(records),
                  'seconds_watch_cumulative':total,'peak_sampled_bytes':peak,
                  'artifact_bytes_excluding_closure':sum(r['bytes'] for r in records)}))
