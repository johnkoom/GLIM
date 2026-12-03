"""Close the audited frozen-loss diagnosis without declaring model improvement."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x):
    p=H/name;assert not p.exists();p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for lock in ('LOCK.json','LOCK_REPAIR.json'):
    for row in load(H/lock)['files']:assert sha(row['path'])==row['sha256'],row['path']
r=load(H/'RESULT.json');a=load(H/'AUDIT.json');parts=load(H/'LOSS_PARTITIONS.json');cd=load(H/'COUNT_DISTINCTIONS.json')
assert r['status']=='ANALYSIS_PENDING_AUDIT' and a['status']=='PASS' and r['new_models']==r['new_fits']==0
by={x['key'][0]:x for x in parts['by_group']};assert sum(x['events'] for x in by.values())==24040
share=sum(by[i]['signed_bits'][0] for i in range(3));allloss=r['total_signed_loss_bits'][0]
assert abs(sum(x['signed_bits'][0] for x in by.values())-allloss)<1e-8
assert abs(by[0]['signed_bits'][2]-r['total_signed_loss_bits'][2])<1e-8
assert all(abs(by[i]['signed_bits'][2])<1e-12 for i in (-1,1,2,3))
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(w)==3 and [x['exit_code'] for x in w]==[1,0,0] and all(x['stopped_for'] is None for x in w)
assert [x['script'] for x in w]==['run.py','run_repaired.py','audit_repaired.py']
seconds=sum(x['seconds'] for x in w);mainseconds=w[0]['seconds']+w[1]['seconds']
assert mainseconds<20 and w[2]['seconds']<20 and seconds<40
peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
prior=load(ROOT/'_glim_parent_excluded_credit_b128_20261007'/'COST.json')['B119_through_B128_measured_child_seconds']
save('COST.json',{'schema':'glim.b129.cost.v1','failed_initial_main_seconds':w[0]['seconds'],'repaired_main_seconds':w[1]['seconds'],
    'audit_seconds':w[2]['seconds'],'total_main_seconds':mainseconds,'total_child_seconds':seconds,'total_child_limit_seconds':40,
    'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,'artifact_limit_bytes':32*1024**2,
    'diagnostic_child_failures':1,'main_attempts':2,'audit_attempts':1,'numerical_repair_versions':1,'original_sources_preserved':True,
    'new_model_fits':0,'B119_through_B129_measured_child_seconds':prior+seconds,
    'preparation_reporting_redteam_walltime_measured':False,'whole_LM_or_energy_cost_measured':False})
report=ROOT/'GLIM_공유손실_B129_집합내차이와신뢰비중_진단_2026-10-07.md'
save('DECISION.json',{'schema':'glim.b129.decision.v1','unit_execution_status':'COMPLETE',
    'analysis_status':'COMPLETE_FROZEN_SHARING_LOSS_DIAGNOSIS','raw_result_pending_state_preserved':True,'audit_status':a['status'],
    'previous_research_goal_turn_classification':'progress','configuration_interlude_counted_as_experiment':False,
    'whole_minus_separate_loss_bits':allloss,'inside_recorded_group_loss_bits':share,'inside_recorded_group_net_loss_percent':100*share/allloss,
    'outside_recorded_group_loss_bits':by[3]['signed_bits'][0],'partial_minus_whole_group0_pool_return_loss_bits':by[0]['signed_bits'][2],
    'inactive_events_zero_loss':by[-1]['events'],'empirical_divergence_is_development_causal_decomposition':False,
    'same_empirical_different_prior_weight_counterexample_verified':True,'new_fits':0,'new_models':0,
    'quality_gate_changed':False,'independent_final_test':False,'native_exclusive_quality_proven':False,
    'next_question':'Freeze groups/R/other fields; cross empirical distribution sharing with source/group prior weights and fixed empty-count fallback',
    'next_question_requires_separate_probability_diagnostic_contract':True,
    'redteam':'Same continuous read-only agent verified preserved source hashes, bounded numerical repair, loss sums and causal scope',
    'redteam_incomplete_non_Korean_response_replaced_by_Korean_review':True,
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,'report':str(report)})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
prefix=('# B129 최신 상태 · 2026-10-07\n\n'
    '동결 예측의 공유 손실 분해를 완료했다. 전체 모델의 분리 기준 대비101.451626비트 순손실 중 '
    '89.6522%는 기록된 공유집합 안에서 발생했다. 부분 기록의76.027072비트 추가 손실은 '
    '첫 집합의 pooled 복귀였다. 새 fit·모델0개, 독립 감사 PASS.\n\n'
    '경험 분포와 부모 비중은 빈도 합산에서 함께 변한다. 경험 분포가 같아도 표본수에 따른 '
    '부모 비중이 다르면 확률이 달라지는 반례를 검산했다. 다음 질문은 두 요소의 교차 대조다. '
    '원인별 손실량은 미확인이다. 첫 수치 검산 실패를 포함한 child3.938478500초. '
    '①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL 활성.\n\n'
    '근거: GLIM_공유손실_B129_집합내차이와신뢰비중_진단_2026-10-07.md\n\n').encode('utf-8')
assert not old.startswith(prefix);road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.py'))+list(H.glob('*.md'))+[report]:
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
save('CLOSURE.json',{'schema':'glim.b129.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'analysis_status':'COMPLETE_FROZEN_SHARING_LOSS_DIAGNOSIS','audit_status':a['status'],'new_model_quality_proof':False,
    'raw_result_pending_state_preserved':True,'final_authored_language_check':'PASS'})
for row in load(H/'CLOSURE.json')['files']:assert sha(row['path'])==row['sha256']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<32*1024**2
print(json.dumps({'status':'COMPLETE_FROZEN_SHARING_LOSS_DIAGNOSIS','audit':a['status'],'child_seconds':seconds,
    'peak_bytes':peak,'artifact_bytes':size,'closure_files':len(files),'goal':'active'}))
