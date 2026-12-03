from pathlib import Path
import hashlib,json,time
from datetime import datetime
from zoneinfo import ZoneInfo
H=Path(__file__).resolve().parent;t0=time.perf_counter()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not (H/'CLOSURE.json').exists()
result=read(H/'RESULT.json');audit=read(H/'FINAL_AUDIT.json');post=read(H/'POST_RESULT.json')
main_watch=read(H/'WATCH.json');post_watch=read(H/'POST_WATCH.json')
assert main_watch['status']==post_watch['status']=='COMPLETED'
assert result['scientific_verdict']=='NO_GAIN_IN_REGISTERED_CROSS_LOCAL_SYNTHETIC_SCOPE'
assert result['fit_calls']==204 and result['fit_candidate_descriptors_including_reuse']==220
assert all(not gate['passed'] for gate in result['gates'])
trace=[json.loads(line) for line in (H/'TRACE.jsonl').read_text(encoding='utf-8').splitlines()]
assert len(trace)==220 and sum(not row['reused_identical_fit'] for row in trace)==204
assert all(row['certified'] and row['gradient_infinity']<=1e-5 for row in trace)
assert post['target_state_matches']==240 and len(post['far_input_counterfactual'])==4
assert audit['matched_JAMO_tested'] and audit['matched_JAMO_probability_error']==0
assert sha(H/'MODELS.json')==read(H/'FREEZE.json')['model_sha256']
models=read(H/'MODELS.json')
old=read(H.parent/'_glim_word_clock_learning_diagnostic_20261009'/'FROZEN_MODELS.json')['RECURRENT']
assert models['local_counts']==old['counts'] and models['local_descriptor']==old['descriptor']
for name in ('START.json','POST_START.json'):
    for record in read(H/name)['files']:assert sha(Path(record['path']))==record['sha256'],record['path']
goal_sha=sha(H.parent/'GLIM_DEFAULT_GOAL.md')
assert goal_sha=='827ac251b17928ec14df16370f4fb75c34bd30ac83432fe45ca8def35499c221'
seconds=main_watch['seconds_total']+post_watch['seconds_total']+read(H/'PREPARATION.json')['seconds_executable_preparation']
assert seconds<60
peak=max(main_watch['combined_peak_sampled_working_set_bytes'],post_watch['combined_peak_sampled_working_set_bytes'])
assert peak<256*1024**2
decision={'scientific_verdict':result['scientific_verdict'],'bundle_execution':'COMPLETED_AND_CLOSED',
          'next_action':'CLOSE_FIXED_PARENT_RESPONSE_QUALITY_RETAIN_LEARNED_PERSISTENT_TRANSITION',
          'bounded_positive':'LEARNED_PREFIX_BIT_PARITY_WITH_FROZEN_FAR_INPUT_DEPENDENCE',
          'not_unique_best_program':True,'natural_ready':False,'new_natural_authorization':False,
          'new_natural_evidence':False,'GLIM_exclusive_quality':False,'whole_cost_win':False,
          'stage2_completion':False,'whole_goal_achieved':False,'goal_sha256':goal_sha,
          'fit_calls':204,'candidate_records':220,'seconds_measured_preparation_and_watch':seconds,
          'post_static_preparation_seconds':None,'source_report_redteam_seconds':None,
          'peak_sampled_combined_working_set_bytes':peak,'automatic_retry':False}
with (H/'DECISION.json').open('x',encoding='utf-8') as file:json.dump(decision,file,indent=2)
with (H/'CLOSURE_CHECK.json').open('x',encoding='utf-8') as file:
    json.dump({'frozen_sources_inputs_models_unchanged':True,'gradient_and_gate_checks':True,
               'administrative_verification_seconds':time.perf_counter()-t0},file,indent=2)
paths=[p for p in H.rglob('*') if p.is_file()]
paths.append(H.parent/'GLIM_지속관계반응_합성학습_결과_2026-10-11.md')
records=[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(paths)]
assert sum(r['bytes'] for r in records)<32*1024**2
value={'status':'REGISTERED_SYNTHETIC_BUNDLE_CLOSED_NO_NATURAL_RUN',
       'issued_at_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
       'scientific_verdict':result['scientific_verdict'],'files':records}
with (H/'CLOSURE.json').open('x',encoding='utf-8') as file:json.dump(value,file,indent=2)
assert all(sha(Path(r['path']))==r['sha256'] for r in records)
print(json.dumps({'status':value['status'],'files':len(records),'seconds_measured':seconds,
                  'peak_sampled_bytes':peak,'artifact_bytes_without_closure':sum(r['bytes'] for r in records)}))
