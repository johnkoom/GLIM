"""Verify retained records and close preparation; does not fit or score."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone, timedelta

H=Path(__file__).resolve().parent;ROOT=H.parent
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(name,value):
    with (H/name).open('x',encoding='utf-8') as file:json.dump(value,file,indent=2,ensure_ascii=False)

checked=[]
for name in ('COMPONENT_START.json','COMPONENT_REPAIR_START.json'):
    record=read(H/name)
    for item in record['files']:
        path=Path(item['path']);assert digest(path)==item['sha256'],str(path)
        checked.append(str(path))
prior=ROOT/'_glim_ordered_word_function_execution_20261009'/'CLOSURE.json'
old=read(prior)
for item in old['files']:
    path=Path(item['path']);assert digest(path)==item['sha256'],str(path)
# The operational script has no corpus reads.
report=ROOT/'GLIM_학습형어절경계전이_준비결과_2026-10-09.md'
assert report.exists()
goal=ROOT/'GLIM_DEFAULT_GOAL.md'
assert digest(goal)=='827ac251b17928ec14df16370f4fb75c34bd30ac83432fe45ca8def35499c221'
first=read(H/'COMPONENT_WATCH.json');repair=read(H/'COMPONENT_REPAIR_WATCH.json')
result=read(H/'COMPONENT_REPAIR_RESULT.json')
assert first['reason']=='IMPLEMENTATION_MISMATCH' and first['exit_code']==1
assert repair['status']=='COMPLETED' and repair['exit_code']==0
assert result['status']=='PASS_WORD_CLOCK_COMPONENT_SCOPE'
assert result['matched_JAMO_predicates']==11172*58
assert result['state_visits']==72576 and result['illegal_row_rejections']==3
elapsed=first['seconds_total']+repair['seconds_total'];assert elapsed<15
peak=max(first['combined_peak_sampled_working_set_bytes'],repair['combined_peak_sampled_working_set_bytes'])
assert peak<128*1024**2
assert result['fits']==result['credits']==result['probability_queries']==result['natural_corpus_reads']==0
decision={'preparation':'COMPLETED_WITH_COMPONENT_CHECK',
  'scientific_verdict':'PASS_WORD_CLOCK_COMPONENT_SCOPE',
  'first_attempt_verdict':'IMPLEMENTATION_MISMATCH_TEST_FIXTURE_CONSTANT_BIT',
  'manual_repair_in_remaining_budget':True,'natural_execution_ready':False,
  'next_natural_execution_authorized':False,'next_action':'PREPARE_LEARNING_AND_INTEGRATION_VALIDATION',
  'changed_mechanism':'Whole-table loss selection at word boundaries; accumulated state beyond last two chunks',
  'algorithm_fitted':False,'natural_quality_proved':False,'native_exclusive_claim':False,
  'whole_lm_cost_measured':False,'whole_goal_achieved':False,
  'goal_status_at_last_tool_check':'active',
  'sequential_stages':{'1':'100%(4/4)','2':'83%(5/6)','3':'0% waiting','4':'0% waiting','5':'0% waiting','6':'0% waiting'},
  'fixture_state_visits':result['state_visits'],'matched_predicates':result['matched_JAMO_predicates'],
  'watch_seconds_cumulative':elapsed,'peak_sampled_working_set_bytes':peak,
  'static_source_check_seconds_separate':0.0351084,
  'preparation_and_reporting_wall_time':'UNMEASURED',
  'original_failure_retained':True,'automatic_retry':False}
write('DECISION.json',decision)
write('RETENTION_AUDIT.json',{'status':'PASS_HASH_AND_LIMIT_RETENTION_SCOPE',
  'initial_and_repair_frozen_entries_verified':len(checked),
  'prior_natural_closure_entries_verified':len(old['files']),
  'prior_closure_sha256':digest(prior),'goal_sha256':digest(goal),
  'total_watch_seconds':elapsed,'sampled_memory_bytes':peak,
  'numerical_learning_or_parent_probability_audit':False})
files=[{'path':str(p),'sha256':digest(p),'bytes':p.stat().st_size}
       for p in sorted(H.rglob('*')) if p.is_file()]
files.append({'path':str(report),'sha256':digest(report),'bytes':report.stat().st_size})
write('CLOSURE.json',{'status':'PREPARATION_AND_COMPONENT_BUNDLE_CLOSED_NO_NATURAL_RUN',
  'issued_at_kst':datetime.now(timezone(timedelta(hours=9))).isoformat(),
  'scientific_verdict':decision['scientific_verdict'],
  'initial_failure_preserved':True,'next_natural_execution_authorized':False,
  'files':files,'report_sha256':digest(report)})
print(json.dumps({'closure':'COMPLETED','files':len(files),'decision':decision},ensure_ascii=True))
