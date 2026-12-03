"""Preserve failed adoption with positive partial-output diagnostic evidence."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    assert not p.exists(),p;p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
r=load(H/'RESULT.json');audit=load(H/'AUDIT.json');births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json')
assert r['status']=='NO_GAIN_IN_PARTIAL_OUTPUT_MERGE_SCOPE' and audit['status']=='PASS'
assert all(m['field'] is None and not m['groups'] for k,m in load(H/'MODEL.json').items() if k.startswith('MERGE'))
cs=[x for x in checks['TRUE'] if x['field']=='C'];assert len(cs)==7
assert all(x['gain_bits']>x['penalty_bits'] and all(y>0 for y in x['doc_gain_bits']) and x['rejection_reasons']==['PROP_GROUP_SUPPORT','CONF_GROUP_SUPPORT'] for x in cs)
assert max(cs,key=lambda x:x['score'])['groups']==births['TRUE']['C']['states'][0]['groups']
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(w)==2 and all(x['exit_code']==0 and x['stopped_for'] is None for x in w)
seconds=sum(x['seconds'] for x in w);peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
prior=load(ROOT/'_glim_relation_group_merge_b125_20261007'/'COST.json')['B119_through_B125_measured_child_seconds']
save(H/'COST.json',{'schema':'glim.b126.cost.v1','main_seconds':w[0]['seconds'],'audit_seconds':w[1]['seconds'],'total_child_seconds':seconds,
    'total_child_limit_seconds':60,'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,'artifact_limit_bytes':64*1024**2,
    'failures':0,'main_reruns':0,'audit_reruns':0,'source_revisions_after_first_lock':0,
    'B119_through_B126_measured_child_seconds':prior+seconds,'preparation_reporting_redteam_walltime_measured':False,'whole_LM_or_energy_cost_measured':False})
report=ROOT/'GLIM_부분출력_관계집합_B126_초성신호와채택실패_2026-10-07.md'
save(H/'DECISION.json',{'schema':'glim.b126.decision.v1','unit_execution_status':'COMPLETE','registered_status':r['status'],'audit_status':audit['status'],
    'partial_C_CONF_positive_signal':True,'C_all_seven_candidates_positive_in_all_seven_docs':True,'C_candidates_rejected_only_for_group_support':True,
    'C_PROP_merge_gain_bits':births['TRUE']['C']['states'][-1]['doc_excluded_score']-births['TRUE']['C']['states'][0]['doc_excluded_score'],
    'C_CONF_initial_gain_bits':cs[0]['gain_bits'],'C_CONF_final_gain_bits':cs[-1]['gain_bits'],
    'C_highest_gain_minus_penalty_partition_before_merging':True,'automatic_merge_adoption_proven':False,
    'SEPARATE_C_predeclared_control_bpc':r['bpc'][7],'SEPARATE_C_difference_vs_B124_bpc':r['bpc'][5]-r['bpc'][7],
    'new_count_groups_generated':True,'adopted_new_group_model':False,'TRUE_JAMO_equal':True,'native_exclusive_quality_proven':False,
    'full_OOF':False,'parent_R_document_excluded':False,'independent_final_test':False,'single_causal_failure_isolated':False,
    'next_question':'Predefine evidence-bearing relation writes and unsupported-group pooled fallback; compare B115/B64-66/CFOR first; no threshold lowering or rejected-path reselection',
    'redteam':'Same continuous read-only agent checked pre-run code and final support-only C rejection with initial-split versus merge distinction',
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,'report':str(report)})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
prefix=('# B126 최신 상태 ·2026-10-07\n\n'
    '한 출력단계만 관계count집합을 배우는 자연실행·독립감사 완료. 초성C는 TRUE/JAMO 23→17집합,6합치기, '
    'CONF 일곱후보 모두7/7문서양수·벌점초과. PROP지원1/CONF지원0집합 때문에 전체채택거절. '
    'V/T는 원시CONF악화. 사전SEPARATE_C대조6.360170612,모든MERGE는NONE6.380669877.\n\n'
    'NO_GAIN_IN_PARTIAL_OUTPUT_MERGE_SCOPE와 제한된C자연신호를 함께보존. 합치기자체PROP이득0.586901bit, '
    'CONF gain−penalty 최고는초기분리. 자동합치기성공·고유native·독립최종성과아님. '
    '다음질문은 근거있는관계기록/희귀관계pooled복귀의 사전규칙설계와 B115/B64~66/CFOR계보대조. '
    '같은경로재선택·지원문턱수리없음. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성.\n\n'
    '근거: GLIM_부분출력_관계집합_B126_초성신호와채택실패_2026-10-07.md\n\n').encode('utf-8')
assert not old.startswith(prefix);road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.py'))+list(H.glob('*.md'))+list(H.glob('*.in'))+[report]:
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
save(H/'CLOSURE.json',{'schema':'glim.b126.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE','files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'registered_status':r['status'],'new_natural_model_quality_evidence':True,'independent_final_quality_proof':False})
for row in load(H/'CLOSURE.json')['files']:assert sha(row['path'])==row['sha256']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<64*1024**2
print(json.dumps({'status':r['status'],'audit':audit['status'],'child_seconds':seconds,'peak_bytes':peak,'artifact_bytes':size,'closure_files':len(files),'goal':'active'}))
