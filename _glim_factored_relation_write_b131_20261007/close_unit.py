"""Close audited B131 and retain a separate, unexecuted mechanism design."""
import ast, collections, hashlib, json, math
from pathlib import Path

H=Path(__file__).resolve().parent
ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,data):
    p=H/name
    assert not p.exists(),p
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

for item in load(H/'LOCK.json')['files']:
    assert sha(item['path'])==item['sha256'],item['path']
r=load(H/'RESULT.json');a=load(H/'AUDIT.json')
assert r['status']=='NO_GAIN_IN_FACTORED_RELATION_WRITE_SCOPE'
assert a['status']=='PASS' and not r['quality_gate']
assert r['selected']['FACTORED_TRUE']==r['selected']['COUPLED_TRUE']==[]
assert r['bpc'][44]==r['bpc'][43]==r['bpc'][7]
assert r['primary']==44 and len(r['references'])==45
assert r['proposals_total']==a['merge_proposals_checked']==6513
assert not r['full_OOF'] and not r['independent_final_test']

records={}
for kind in ('TRUE','SHUFFLE','JAMO'):
    for mode in ('COUPLED','FACTORED'):
        b=load(H/(kind+'_'+mode+'_BIRTH.json'))
        c=load(H/(kind+'_'+mode+'_CONFIRMATION.json'))
        nodes=c['node_bank']
        positive=sum(x['gain_bits']>0 for x in nodes)
        negative=sum(x['gain_bits']<0 for x in nodes)
        best=max(nodes,key=lambda x:x['gain_bits']) if nodes else None
        records[mode+'_'+kind]={
            'proposals':len(b['evaluations']),'actions':len(b['actions']),
            'final_PROP_gain_vs_separated_bits':b['states'][-1]['gain_vs_separated_bits'],
            'positive_raw_CONF_nodes':positive,'negative_raw_CONF_nodes':negative,
            'CONF_nodes':len(nodes),'CONF_paths':len(c['path_bank']),
            'accepted_nodes':[x for x in nodes if x['accepted']],
            'rejection_reason_histogram':dict(collections.Counter(y for x in nodes for y in x['rejection_reasons'])),
            'support_PROP_min':min(x['support_propose'] for x in nodes),
            'support_CONF_min':min(x['support_confirm'] for x in nodes),
            'best_raw_CONF_node_for_description_only':best}
t=records['FACTORED_TRUE']
assert t['positive_raw_CONF_nodes']==t['negative_raw_CONF_nodes']==8
assert t['support_PROP_min']==30 and t['support_CONF_min']==18
assert t['rejection_reason_histogram']=={'NODE_GAIN_BELOW_PENALTY':16,'DOCUMENT_SIGN_GATE':9}
assert len(records['FACTORED_SHUFFLE']['accepted_nodes'])==2
save('DIAGNOSIS.json',{'schema':'glim.b131.diagnosis.v1','models':records,
    'best_nodes_are_posthoc_description_not_reselected_models':True,
    'SHUFFLE_improvement_vs_own_separated_bits':r['bits'][45]-r['bits'][46],
    'SHUFFLE_loss_vs_native_separated_bits':r['bits'][46]-r['bits'][7],
    'native_failure_is_insufficient_gain_not_deployed_probability_worsening':True,
    'support_only_or_penalty_only_explanation_refuted_in_this_scope':True,
    'sharing_impossibility_or_unique_training_cause_proven':False})

watch=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(watch)==2 and [x['script'] for x in watch]==['run.py','audit.py']
assert all(x['exit_code']==0 and x['stopped_for'] is None and x['seconds']<30 for x in watch)
seconds=math.fsum(x['seconds'] for x in watch)
peak=max(x[k] for x in watch for k in ('peak_working_set_bytes','max_sampled_private_bytes','peak_pagefile_bytes'))
assert seconds<60 and peak<256*1024**2
prior=load(ROOT/'_glim_mean_confidence_b130_20261007'/'COST.json')['B119_through_B130_measured_child_seconds']
save('COST.json',{'schema':'glim.b131.cost.v1','main_seconds':watch[0]['seconds'],'audit_seconds':watch[1]['seconds'],
    'total_child_seconds':seconds,'total_child_limit_seconds':60,'peak_measured_bytes':peak,
    'memory_limit_bytes':256*1024**2,'artifact_limit_bytes':64*1024**2,'failures':0,'main_attempts':1,'audit_attempts':1,
    'new_parent_fits':0,'new_learning_paths':6,'new_model_states':6,'new_independent_algorithm_principles':False,
    'B119_through_B131_measured_child_seconds':prior+seconds,
    'preparation_reporting_redteam_walltime_measured':False,'whole_LM_or_energy_cost_measured':False})

report=ROOT/'GLIM_공유대상학습_B131_제안과확인기준_결과_2026-10-07.md'
design=ROOT/'GLIM_공유단위_입력집합과출력부분집합_설계검토_2026-10-07.md'
assert report.exists() and design.exists() and (H/'REDTEAM_REVIEW.md').exists()
save('DECISION.json',{'schema':'glim.b131.decision.v1','unit_execution_status':'COMPLETE',
    'analysis_status':'COMPLETE_FACTORED_RELATION_WRITE_DIAGNOSIS','scientific_verdict':r['status'],
    'audit_status':a['status'],'raw_result_preserved':True,
    'previous_research_goal_turn_classification':'progress','configuration_interlude_counted_as_research':False,
    'current_goal_turn_classification':'progress','native_adopted_groups':0,'native_probability_equals_SEPARATE_C':True,
    'TRUE_and_JAMO_identical':True,'SHUFFLE_own_baseline_signal_is_native_discovery':False,
    'FACTORED_and_COUPLED_equal_search_capacity':False,'membership_opcode_effect_is_single_factor_causal':False,
    'new_parents_refitted_and_independently_audited':False,'all_development_contexts_dense_audited':False,
    'production_empty_and_mixed_fixtures_independently_replayed':False,
    'native_exclusive_quality_proven':False,'independent_final_test':False,'full_OOF':False,
    'next_question':'Learn input G and output subset S; preserve each source subset mass and all outside probabilities',
    'next_design_status':'MATHEMATICAL_DEFINITION_AND_PARTIAL_LINEAGE_REVIEW_ONLY',
    'next_natural_contract_created':False,'next_natural_execution_started':False,
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,
    'report':str(report),'next_design':str(design),'redteam_review':str(H/'REDTEAM_REVIEW.md')})

road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md'
old=road.read_bytes()
assert old.startswith('# B130 최신'.encode('utf-8'))
prefix=('# B131 최신 상태 · 2026-10-07\n\n'
    '입력 공유집합과 평균/자료량 opcode를 함께 학습하고 독립 감사까지 완료했다. '
    'native PROP +56.624304비트,CONF16node 전부 벌점 미달이며8node 원시 악화·9node 문서 부호 실패다. '
    '지원 부족 탈락은 없다. NONE의BPC6.360170612는분리기준과같다. '
    'NO_GAIN_IN_FACTORED_RELATION_WRITE_SCOPE,child8.621578600초,실패0.\n\n'
    '다음은 입력G/출력S의부분조건부비율 공유와source별S질량 보존을 정의한 설계 검토다. '
    '기존차이보존/신뢰선택/조건부출력과의계보와후보언어 검토가남았다. '
    '새자연실행계약과실행은없다.①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL 활성.\n\n'
    '근거: GLIM_공유대상학습_B131_제안과확인기준_결과_2026-10-07.md\n\n').encode('utf-8')
road.write_bytes(prefix+old)
assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.py'))+list(H.glob('*.md'))+[report,design]:
    s=p.read_text(encoding='utf-8-sig')
    assert not any('\u3400'<=v<='\u9fff' or '\u3040'<=v<='\u30ff' or v=='\u3002' for v in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report,design]
save('CLOSURE.json',{'schema':'glim.b131.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'analysis_status':'COMPLETE_FACTORED_RELATION_WRITE_DIAGNOSIS','audit_status':a['status'],
    'whole_goal_status':'active','raw_result_preserved':True,'final_authored_language_check':'PASS'})
for item in load(H/'CLOSURE.json')['files']:
    assert sha(item['path'])==item['sha256'],item['path']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file())
assert size<64*1024**2
print(json.dumps({'status':'COMPLETE_FACTORED_RELATION_WRITE_DIAGNOSIS','audit':a['status'],'child_seconds':seconds,
    'peak_bytes':peak,'artifact_bytes':size,'closure_files':len(files),'goal':'active'}))
