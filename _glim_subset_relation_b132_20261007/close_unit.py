"""Preserve audited subset-sharing evidence, costs, and sequential roadmap."""
import ast,collections,hashlib,json,math
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=H/name;assert not p.exists(),p;p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
r=load(H/'RESULT.json');audit=load(H/'AUDIT.json');births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json')
assert r['status']=='NO_GAIN_IN_SUBSET_RELATION_SCOPE' and audit['status']=='PASS' and not r['quality_gate']
assert r['selected']['PART_TRUE']==r['selected']['WHOLE_TRUE']==r['selected']['PART_JAMO']==[]
assert r['bpc'][49]==r['bpc'][50]==r['bpc'][52]==r['bpc'][7] and r['proposals_total']==audit['proposals_checked']==3315
assert r['primary']==49 and len(r['references'])==48 and not r['full_OOF'] and not r['independent_final_test']
records={}
for name,birth in births.items():
    nodes=checks[name]['node_bank'];best=max(nodes,key=lambda x:x['gain_bits']) if nodes else None
    largest=max(birth['evaluations'],key=lambda x:x['raw_gain_bits'])
    selected=next((n for n in nodes if n['node']==largest['node']),None)
    records[name]={'proposals':len(birth['evaluations']),'positive_raw_PROP_candidates':sum(x['raw_gain_bits']>0 for x in birth['evaluations']),
        'proposed_rules':len(birth['states'][-1]['nodes']),'PROP_final_gain_bits':birth['states'][-1]['gain_bits'],
        'CONF_nodes':len(nodes),'CONF_paths':len(checks[name]['path_bank']),'positive_raw_CONF_nodes':sum(x['gain_bits']>0 for x in nodes),
        'negative_raw_CONF_nodes':sum(x['gain_bits']<0 for x in nodes),'accepted_nodes':[n for n in nodes if n['accepted']],
        'rejection_reason_histogram':dict(collections.Counter(v for n in nodes for v in n['rejection_reasons'])),
        'largest_PROP_candidate':largest,'largest_PROP_candidate_confirmation':selected,'largest_raw_CONF_node_for_description_only':best}
native=records['PART_TRUE'];assert native['proposed_rules']==3
assert native['rejection_reason_histogram']=={'PROP_RECTANGLE_SUPPORT':1,'NODE_GAIN_BELOW_PENALTY':3,'DOCUMENT_SIGN_GATE':3}
assert native['largest_PROP_candidate_confirmation']['support_propose']==1210 and native['largest_PROP_candidate_confirmation']['support_confirm']==897
assert native['largest_PROP_candidate_confirmation']['gain_bits']<0
save('DIAGNOSIS.json',{'schema':'glim.b132.diagnosis.v1','models':records,
    'native_partial_loss_vs_SEPARATE_C_bits':r['bits'][49]-r['bits'][7],
    'SHUFFLE_loss_vs_own_separated_bits':r['bits'][51]-r['bits'][11],
    'SHUFFLE_loss_vs_native_separated_bits':r['bits'][51]-r['bits'][7],
    'largest_native_rule_failure_not_explained_by_low_support_alone':True,
    'largest_native_rule_failure_not_explained_by_penalty_alone':True,
    'context_mixing_is_proven_training_cause':False,'all_partial_sharing_impossible':False,
    'PART_and_WHOLE_equal_search_capacity':False,'posthoc_diagnostics_used_to_reselect':False})
watch=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(watch)==2 and [w['script'] for w in watch]==['run.py','audit.py']
assert all(w['exit_code']==0 and w['stopped_for'] is None and w['seconds']<30 for w in watch)
seconds=math.fsum(w['seconds'] for w in watch);peak=max(w[k] for w in watch for k in ('peak_working_set_bytes','max_sampled_private_bytes','peak_pagefile_bytes'))
assert seconds<60 and peak<256*1024**2
prior=load(ROOT/'_glim_factored_relation_write_b131_20261007'/'COST.json')['B119_through_B131_measured_child_seconds']
save('COST.json',{'schema':'glim.b132.cost.v1','main_seconds':watch[0]['seconds'],'audit_seconds':watch[1]['seconds'],
    'total_child_seconds':seconds,'total_child_limit_seconds':60,'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,
    'artifact_limit_bytes':64*1024**2,'child_failures':0,'main_attempts':1,'audit_attempts':1,
    'static_preflight_assertion_failures':1,'pre_execution_read_only_code_corrections':2,
    'new_parent_fits':0,'independent_used_parent_reconstructions':8,'new_learning_paths':4,'new_model_states':4,
    'B119_through_B132_measured_child_seconds':prior+seconds,'preparation_reporting_redteam_walltime_measured':False,
    'whole_LM_or_energy_cost_measured':False})
report=ROOT/'GLIM_부분출력비율공유_B132_자연확인과독립감사_2026-10-07.md'
assert report.exists() and (H/'REDTEAM_REVIEW.md').exists()
save('DECISION.json',{'schema':'glim.b132.decision.v1','unit_execution_status':'COMPLETE','analysis_status':'COMPLETE_SUBSET_RELATION_DIAGNOSIS',
    'scientific_verdict':r['status'],'audit_status':audit['status'],'raw_result_preserved':True,'current_goal_turn_classification':'progress',
    'previous_research_goal_turn_classification':'progress','configuration_interlude_counted_as_research':False,
    'native_adopted_rules':0,'native_probability_equals_SEPARATE_C':True,'TRUE_and_JAMO_identical':True,
    'partial_mass_preservation_proven_in_registered_tests':True,'all_development_contexts_dense_audited':False,
    'new_core_imported_by_audit':False,'condition_language_learned':False,'native_exclusive_quality_proven':False,
    'independent_final_test':False,'full_OOF':False,'whole_LM_cost_advantage_measured':False,
    'next_question':'Which word/context relation permits structural address sharing without assuming equal successor ratios across all contexts?',
    'next_design_status':'QUESTION_ONLY_REQUIRES_NEAREST_LEGACY_MECHANISM_COMPARISON','next_natural_contract_created':False,
    'next_natural_execution_started':False,'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,
    'report':str(report),'redteam_review':str(H/'REDTEAM_REVIEW.md')})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
assert old.startswith('# B131 최신'.encode('utf-8'))
prefix=('# B132 최신 상태 · 2026-10-07\n\n'
    '입력 종성 집합과 출력 초성 부분집합의 비율 공유를 구현·학습·독립 감사했다. '
    'source별 부분질량·밖확률 보존과 원래 SEP 비율이 같은 합성의 불변성은 PASS다. '
    '자연 TRUE의3규칙은 모두 거절됐다. 가장 큰 PROP +13.966591비트는 CONF −7.446190비트이며 지원1210/897이다. '
    'NONE BPC6.360170612는분리기준과같다. NO_GAIN_IN_SUBSET_RELATION_SCOPE. '
    f'child{seconds:.9f}초,child실패0;별도정적상한검사오류1·실행전수리2를보존했다.\n\n'
    '다음 질문은 종성만 같은 모든 문맥을 평균하는 대신 단어·문맥·후속 관계에서 공유할 단위를 어떻게 정하는가다. '
    '과거 B109~B111/CFOR/상대관계 계보와 새로운 실패 메커니즘 대조가 필요하다. '
    '새가설 확정·자연계약·후속실행은없다.①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%,GOAL 활성.\n\n'
    '근거: GLIM_부분출력비율공유_B132_자연확인과독립감사_2026-10-07.md\n\n').encode('utf-8')
road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.py'))+list(H.glob('*.md'))+[report]:
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=v<='\u9fff' or '\u3040'<=v<='\u30ff' or v=='\u3002' for v in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
save('CLOSURE.json',{'schema':'glim.b132.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'analysis_status':'COMPLETE_SUBSET_RELATION_DIAGNOSIS','audit_status':audit['status'],'whole_goal_status':'active',
    'raw_result_preserved':True,'final_authored_language_check':'PASS'})
for x in load(H/'CLOSURE.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<64*1024**2
print(json.dumps({'status':'COMPLETE_SUBSET_RELATION_DIAGNOSIS','audit':'PASS','child_seconds':seconds,'peak_bytes':peak,
    'artifact_bytes':size,'closure_files':len(files),'whole_goal':'active'}))
