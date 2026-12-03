"""Close the bounded sparse-record diagnostic while keeping the whole goal active."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,o):
    assert not p.exists(),p;p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
r=load(H/'RESULT.json');audit=load(H/'AUDIT.json');births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');models=load(H/'MODEL.json')
assert r['status']=='NO_GAIN_IN_SPARSE_RELATION_WRITE_SCOPE' and audit['status']=='PASS' and not r['quality_gate']
mg=models['M_WHOLE_TRUE'];dg=models['D_WHOLE_TRUE'];pg=models['D_PARTIAL_TRUE']
assert mg['groups']==[131329,2686994,248826596] and dg['groups']==mg['groups'][1:] and pg['groups']==[2686994]
assert mg['hist'][1:]==dg['hist'] and dg['hist'][0]==pg['hist'][0] and dg['hist'][-1]==pg['hist'][-1]
assert models['M_PARTIAL_TRUE']['hist']==pg['hist'] and all(models[name]['field'] is None for name in models if name.endswith('_SHUFFLE'))
picked=[p for p in checks['TRUE']['M']['path_bank']['WHOLE'] if p['field']=='C' and p['groups']==mg['groups'] and p['accepted']]
assert picked and all(x>0 for x in picked[0]['doc_gain_bits'])
nodes=[n for n in checks['TRUE']['M']['node_bank'] if n['field']=='C' and n['mask'] in mg['groups']]
assert min(n['support_propose'] for n in nodes)==389 and min(n['support_confirm'] for n in nodes)==227
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(w)==2 and all(x['exit_code']==0 and x['stopped_for'] is None for x in w)
seconds=sum(x['seconds'] for x in w);peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
prior=load(ROOT/'_glim_partial_output_merge_b126_20261007'/'COST.json')['B119_through_B126_measured_child_seconds']
save(H/'COST.json',{'schema':'glim.b127.cost.v1','main_seconds':w[0]['seconds'],'audit_seconds':w[1]['seconds'],'total_child_seconds':seconds,
    'total_child_limit_seconds':60,'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,'artifact_limit_bytes':64*1024**2,
    'natural_execution_failures':0,'main_reruns':0,'audit_reruns':0,'learning_source_revisions_after_first_lock':0,
    'B119_through_B127_measured_child_seconds':prior+seconds,'preparation_reporting_redteam_walltime_measured':False,'whole_LM_or_energy_cost_measured':False})
report=ROOT/'GLIM_부분관계기록_B127_집합채택과삭제악화_결과_2026-10-07.md'
mc=births['TRUE']['M']['C'];dc=births['TRUE']['D']['C']
save(H/'DECISION.json',{'schema':'glim.b127.decision.v1','unit_execution_status':'COMPLETE','previous_goal_turn_classification':'progress',
    'registered_status':r['status'],'audit_status':audit['status'],'automatic_count_group_CONF_adoption_occurred':True,
    'whole_quality_adoption_proven':False,'M_WHOLE_C_groups':mg['groups'],'M_WHOLE_CONF_gain_bits':picked[0]['gain_bits'],
    'M_WHOLE_CONF_penalty_bits':picked[0]['penalty_bits'],'M_WHOLE_min_PROP_support':389,'M_WHOLE_min_CONF_support':227,
    'M_C_PROP_raw_log_gain_bits':mc['states'][-1]['doc_excluded_score']-mc['states'][0]['doc_excluded_score'],
    'M_C_PROP_penalized_gain_bits':mc['states'][-1]['penalized_score']-mc['states'][0]['penalized_score'],
    'D_C_PROP_raw_log_gain_bits':dc['states'][-1]['doc_excluded_score']-dc['states'][0]['doc_excluded_score'],
    'M_WHOLE_bpc':r['bpc'][19],'D_WHOLE_bpc':r['bpc'][21],'D_PARTIAL_bpc':r['bpc'][22],
    'M_WHOLE_minus_strong_SEPARATE_C_bpc':r['bpc'][19]-r['bpc'][7],
    'deployed_model_removal_effect_count_identity_verified':True,'pool_return_of_131329_bpc_worsening':r['bpc'][21]-r['bpc'][19],
    'pool_return_of_248826596_bpc_worsening':r['bpc'][22]-r['bpc'][21],
    'three_training_DROP_causes_isolated':False,'partial_record_policy_improved_development':False,'native_exclusive_quality_proven':False,
    'TRUE_JAMO_equal':True,'full_OOF':False,'parent_R_document_excluded':False,'independent_final_test':False,
    'next_question':'Exclude evaluated document from parent R counts and all priors consistently; hold search, description and CONF policies fixed; include parent fitting cost',
    'redteam':'Same continuous read-only agent checked design, locked source and final raw-score/cost-score and deployed-group removal distinctions',
    'report_draft_language_cleanup_before_closure':True,'natural_code_or_results_changed_during_reporting':False,
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,'report':str(report)})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
prefix=('# B127 최신 상태 ·2026-10-07\n\n'
    '주소 기술길이 목적의 집합 합치기/삭제와 전체/부분 기록의 2×2 자연 진단·독립감사 완료. '
    'TRUE/JAMO 초성 MERGE_ONLY3집합이 CONF 지원·이득·7/7문서 관문 통과. '
    '개발6.364712987은 종성별초성6.360170612보다 나쁨. 삭제2집합6.367615692,부분1집합6.373184390. '
    'NO_GAIN_IN_SPARSE_RELATION_WRITE_SCOPE. 제한된 자동count공유집합채택과 최강품질실패를 구분.\n\n'
    'PROP 원시우도−105.171353bit,selector651→91bit절약으로목적개선. '
    '배포모델의나머지count동일 검증: 두집합각각pooled복귀가개발악화. 학습3DROP원인과일반인과는미확인. '
    '다음질문은 평가문서를Rcount/prior에서도제외한Credit 대조·부모fit비용포함. '
    '지원/벌점/seed수리·거절경로재선택없음. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성.\n\n'
    '근거: GLIM_부분관계기록_B127_집합채택과삭제악화_결과_2026-10-07.md\n\n').encode('utf-8')
assert not old.startswith(prefix);road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.py'))+list(H.glob('*.md'))+list(H.glob('*.in'))+[report]:
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
save(H/'CLOSURE.json',{'schema':'glim.b127.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'registered_status':r['status'],'CONF_count_group_adoption_occurred':True,'independent_final_quality_proof':False,'final_authored_language_check':'PASS'})
for row in load(H/'CLOSURE.json')['files']:assert sha(row['path'])==row['sha256']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<64*1024**2
print(json.dumps({'status':r['status'],'audit':audit['status'],'child_seconds':seconds,'peak_bytes':peak,'artifact_bytes':size,'closure_files':len(files),'goal':'active'}))
