"""Preserve the audited read-alias certificate without changing frozen inputs."""
import ast,hashlib,json,math
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
r=load(H/'RESULT.json');audit=load(H/'AUDIT.json');inputs=load(H/'INPUT.json')
assert r['status']=='MECHANISM_REFUTED_READ_SUFFICIENCY_IN_SYNTHETIC_SCOPE' and audit['status']=='PASS'
assert r['probabilities_computed']==audit['all_registered_query_probabilities_checked']==44688
assert inputs['synthetic_symbols']==216 and r['synthetic_parent_fits']==2 and r['new_natural_parent_fits']==0
assert r['parent_used_statistics_equal'] and r['old_reader_probabilities_equal_across_worlds_and_queries']
assert r['canonical_pair_addresses_different'] and not r['new_condition_or_selection_learning']
assert not r['natural_B132_failure_cause_proven'] and not r['full_LM_cost_or_quality_gain']
assert audit['new_run_imported'] is False and audit['natural_rows_read']==0
assert audit['max_prediction_log2_error']<1e-12 and audit['max_Han_mass_error']<1e-12
watch=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(watch)==2 and [w['script'] for w in watch]==['run.py','audit.py']
assert all(w['exit_code']==0 and w['stopped_for'] is None and w['seconds']<20 for w in watch)
seconds=math.fsum(w['seconds'] for w in watch)
peak=max(w[k] for w in watch for k in ('peak_working_set_bytes','max_sampled_private_bytes','peak_pagefile_bytes'))
assert seconds<40 and peak<256*1024**2
prior=load(ROOT/'_glim_subset_relation_b132_20261007'/'COST.json')['B119_through_B132_measured_child_seconds']
save('COST.json',{'schema':'glim.b133.cost.v1','main_seconds':watch[0]['seconds'],'audit_seconds':watch[1]['seconds'],
    'total_child_seconds':seconds,'total_child_limit_seconds':40,'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,
    'artifact_limit_bytes':64*1024**2,'child_failures':0,'main_attempts':1,'audit_attempts':1,'cap_stops':0,'retries':0,
    'pre_execution_contract_clarifications':1,'synthetic_parent_fits':2,'new_natural_parent_fits':0,
    'synthetic_symbols':216,'new_condition_or_selector_learning':0,'B119_through_B133_measured_child_seconds':prior+seconds,
    'preparation_reporting_redteam_walltime_measured':False,'whole_LM_or_energy_cost_measured':False})
report=ROOT/'GLIM_관계조회_B133_같은통계와다른후속관계_2026-10-07.md'
assert report.exists() and (H/'REDTEAM_REVIEW.md').exists() and (H/'MATH.md').exists()
save('DECISION.json',{'schema':'glim.b133.decision.v1','unit_execution_status':'COMPLETE',
    'analysis_status':'COMPLETE_READ_ALIAS_DIAGNOSIS','scientific_verdict':r['status'],'audit_status':audit['status'],
    'raw_result_preserved':True,'current_goal_turn_classification':'progress','previous_research_goal_turn_classification':'progress',
    'configuration_interlude_counted_as_research':False,'native_information_absence_proven':False,
    'current_Write_Read_alias_verified':True,'state_retains_distinct_word_pairs':True,'synthetic_scope_only':True,
    'new_predictive_algorithm_proven':False,'new_natural_learner_executed':False,'natural_B132_failure_cause_proven':False,
    'native_exclusive_quality_proven':False,'independent_final_test':False,'whole_LM_cost_advantage_measured':False,
    'redteam_initial_design_review':'COMPLETE_READ_ONLY','redteam_additional_code_review':'INCOMPLETE_AGENT_USAGE_LIMIT',
    'redteam_post_run_review_completed':False,'continuous_redteam_reused':True,'new_redteam_agents':0,
    'next_question':'How can role-aware relation Write/Read preserve distinguishable successor laws and legal output support before learning structural sharing?',
    'next_design_status':'REQUIREMENTS_ONLY_COMPARE_B111_PAIR_AND_B114_CONDITIONAL_OUTPUT_WITH_CLOSEST_LEGACY',
    'next_natural_contract_created':False,'next_natural_execution_started':False,'whole_goal_status':'active',
    'stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,'report':str(report),
    'redteam_review':str(H/'REDTEAM_REVIEW.md')})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
assert old.startswith('# B132 최신'.encode('utf-8'))
prefix=('# B133 최신 상태 · 2026-10-07\n\n'
    '동일 공백·EOS의 두 합성 world에서 현재 부모·종성 source·pooled 통계가 같지만 두 어절 후속 초성 count는 다름을 확인했다. '
    'state와 canonical 두 어절 주소는 구별을 유지했다. 현재 Read의 사용 key와 모든 44,688개 확률은 같았다. '
    '독립 Unicode 감사 PASS, 최대 log2 오차1.6017132519074588e−16. '
    'MECHANISM_REFUTED_READ_SUFFICIENCY_IN_SYNTHETIC_SCOPE. 자연 실패 원인·새 모델·품질 이득은 미확인이다. '
    f'child{seconds:.9f}초,실패·cap·재실행0. 추가 레드팀 코드 검토는 사용량 제한으로 미완료다.\n\n'
    '다음 설계 조건은 단어 역할·문맥 관계를 Write/Read에 보존하면서 합법 출력 지원을 유지하는가다. '
    'B111 PAIR와 B114 조건부 출력 및 더 가까운 과거 계보를 대조한다. 삼중항 Counter는 검산 대조이며 새 suffix/cache 예측기가 아니다. '
    '새 자연 계약·후속 실행은 없다. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%,GOAL 활성.\n\n'
    '근거: GLIM_관계조회_B133_같은통계와다른후속관계_2026-10-07.md\n\n').encode('utf-8')
road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.py'))+list(H.glob('*.md'))+[report]:
    s=p.read_text(encoding='utf-8-sig')
    assert not any('\u3400'<=v<='\u9fff' or '\u3040'<=v<='\u30ff' or v=='\u3002' for v in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
save('CLOSURE.json',{'schema':'glim.b133.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'analysis_status':'COMPLETE_READ_ALIAS_DIAGNOSIS','audit_status':audit['status'],'whole_goal_status':'active',
    'redteam_additional_code_review':'INCOMPLETE_AGENT_USAGE_LIMIT','raw_result_preserved':True,'final_authored_language_check':'PASS'})
for x in load(H/'CLOSURE.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<64*1024**2
print(json.dumps({'status':'COMPLETE_READ_ALIAS_DIAGNOSIS','audit':'PASS','child_seconds':seconds,'peak_bytes':peak,
    'artifact_bytes':size,'closure_files':len(files),'whole_goal':'active'}))
