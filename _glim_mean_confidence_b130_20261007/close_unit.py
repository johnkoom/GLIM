"""Close a completed diagnostic while preserving the full active objective."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
    p=H/n;assert not p.exists();p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
r=load(H/'RESULT.json');a=load(H/'AUDIT.json')
assert r['status']=='ANALYSIS_PENDING_AUDIT' and a['status']=='PASS'
assert r['new_parent_fits']==r['new_count_fits']==r['new_learned_groups']==0
assert r['loss_vs_SS_bits'][0]==0 and all(x>0 for x in r['loss_vs_SS_bits'][1:])
assert abs(r['effects']['joint']-r['recorded_group_loss_reproduced_bits'])<1e-8
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(w)==2 and [x['script'] for x in w]==['run.py','audit.py']
assert all(x['exit_code']==0 and x['stopped_for'] is None and x['seconds']<20 for x in w)
sec=sum(x['seconds'] for x in w);assert sec<40
peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
assert peak<256*1024**2
prior=load(ROOT/'_glim_frozen_sharing_loss_b129_20261007'/'COST.json')['B119_through_B129_measured_child_seconds']
save('COST.json',{'schema':'glim.b130.cost.v1','main_seconds':w[0]['seconds'],'audit_seconds':w[1]['seconds'],
    'total_child_seconds':sec,'total_child_limit_seconds':40,'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,
    'artifact_limit_bytes':32*1024**2,'failures':0,'main_attempts':1,'audit_attempts':1,'new_parent_and_count_fits':0,
    'B119_through_B130_measured_child_seconds':prior+sec,'preparation_reporting_redteam_walltime_measured':False,
    'whole_LM_or_energy_cost_measured':False})
report=ROOT/'GLIM_공유평균과자료량_B130_교차진단_결과_2026-10-07.md'
save('DECISION.json',{'schema':'glim.b130.decision.v1','unit_execution_status':'COMPLETE',
    'analysis_status':'COMPLETE_FROZEN_MEAN_COUNT_DIAGNOSIS','scientific_verdict':'NO_GAIN_IN_SCOPE',
    'verdict_scope':'Fixed development probability interventions against separated C, no adoption gate',
    'audit_status':a['status'],'raw_pending_result_preserved':True,'previous_research_goal_turn_classification':'progress',
    'configuration_interlude_counted_as_research':False,'current_goal_turn_classification':'progress',
    'mean_only_loss_bits':r['effects']['mean_at_source_N'],'N_only_loss_bits':r['effects']['N_at_source_mean'],
    'combined_loss_bits':r['effects']['joint'],'interaction_bits':r['effects']['interaction'],
    'symmetric_allocation_is_unique_training_cause':False,'both_factors_worsen_total_fixed_development_loss':True,
    'groupwise_signs_differ':True,'outside_policy':'SEPARATE_C_FIXED_FOR_ALL_ARMS','new_fits':0,
    'new_probability_policies':4,'new_groups_or_adoption':False,'independent_final_test':False,
    'production_empty_branch_exercised_by_synthetic_fixture':False,'all_development_contexts_dense_audited':False,
    'redteam':'Same continuous read-only agent verified factor controls, independent counts, full event predictions, dense scope and result limits',
    'next_question':'Learn sharing membership and sharing target separately, with preserved unshared evidence and separated-C comparison',
    'next_learning_contract_or_execution_created':False,'whole_goal_status':'active','stage2_percent':83,
    'stage2_checklist':'5/6','ultimate_goal_percent':0,'report':str(report)})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
prefix=('# B130 최신 상태 · 2026-10-07\n\n'
    '동결 공유집합의 평균/자료량 교차 진단 완료. 집합 밖은 분리 기준으로 고정했다. '
    '평균만 공유하면53.060873비트,자료량만 합산하면49.094706비트,함께 바꾸면90.953613비트 악화했다. '
    '집합별 효과 방향은 달랐다. 신규 fit/집합0,확률 정책4개,독립 감사 PASS,child4.739358100초.\n\n'
    '다음 설계 질문은 공유집합과 공유 대상을 함께 배우면서 종성별 차이를 보존하는가다. '
    '부모 비중만 되돌리는 단일 수리로 이번 손실은 없어지지 않았다. 새 학습 계약/실행은 아직 없다. '
    '①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL 활성.\n\n'
    '근거: GLIM_공유평균과자료량_B130_교차진단_결과_2026-10-07.md\n\n').encode('utf-8')
assert not old.startswith(prefix);road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.py'))+list(H.glob('*.md'))+[report]:
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
save('CLOSURE.json',{'schema':'glim.b130.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'analysis_status':'COMPLETE_FROZEN_MEAN_COUNT_DIAGNOSIS','audit_status':a['status'],
    'whole_goal_status':'active','raw_pending_result_preserved':True,'final_authored_language_check':'PASS'})
for x in load(H/'CLOSURE.json')['files']:assert sha(x['path'])==x['sha256']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<32*1024**2
print(json.dumps({'status':'COMPLETE_FROZEN_MEAN_COUNT_DIAGNOSIS','audit':a['status'],'child_seconds':sec,
    'peak_bytes':peak,'artifact_bytes':size,'closure_files':len(files),'goal':'active'}))
