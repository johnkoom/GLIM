"""Persist bounded group-discovery failure and leave the original goal active."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    assert not p.exists(),p;p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
for row in load(H/'LOCK_01_before_policy_clarification.json')['files']:
    p=Path(row['path'])
    if p.parent==H and p.name in ('core.py','audit.py'):p=H/(p.stem+'_01_before_policy_clarification.py')
    assert sha(p)==row['sha256'],p
r=load(H/'RESULT.json');audit=load(H/'AUDIT.json');b=load(H/'TRUE_BIRTH.json');cs=load(H/'TRUE_CONFIRMATION.json')
assert r['status']=='NO_GAIN_IN_GROUP_MERGE_SCOPE' and audit['status']=='PASS' and all(not m['groups'] for k,m in load(H/'MODEL.json').items() if k.startswith('MERGE'))
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')];assert len(w)==2 and all(x['exit_code']==0 and x['stopped_for'] is None for x in w)
seconds=sum(x['seconds'] for x in w);peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
prior=load(ROOT/'_glim_doc_excluded_growth_b124_20261007'/'COST.json')['B119_through_B124_measured_child_seconds']
save(H/'COST.json',{'schema':'glim.b125.cost.v1','main_seconds':w[0]['seconds'],'audit_seconds':w[1]['seconds'],'total_child_seconds':seconds,
    'total_child_limit_seconds':60,'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,'artifact_limit_bytes':64*1024**2,
    'failures':0,'main_reruns':0,'audit_reruns':0,'pre_run_source_revision_without_natural_runs':True,
    'B119_through_B125_measured_child_seconds':prior+seconds,'preparation_reporting_redteam_walltime_measured':False,'whole_LM_or_energy_cost_measured':False})
pooled=load(ROOT/'_glim_doc_excluded_growth_b124_20261007'/'TRUE_BIRTH.json')['root_doc_excluded_score']
report=ROOT/'GLIM_관계장부_집합합치기_B125_결과와전이실패_2026-10-07.md'
save(H/'DECISION.json',{'schema':'glim.b125.decision.v1','unit_execution_status':'COMPLETE','registered_status':r['status'],'audit_status':audit['status'],
    'new_count_groups_generated':True,'TRUE_groups_start':len(b['states'][0]['groups']),'TRUE_groups_end':len(b['states'][-1]['groups']),
    'TRUE_merge_count':len(b['merges']),'TRUE_proposal_pair_evaluations':len(b['pair_evaluations']),
    'TRUE_PROP_final_gain_vs_frozen_B124_pooled_bits':b['states'][-1]['doc_excluded_score']-pooled,
    'TRUE_PROP_gain_from_merging_bits':b['states'][-1]['doc_excluded_score']-b['states'][0]['doc_excluded_score'],
    'TRUE_CONF_all_proposed_partitions_raw_gain_negative':all(x['gain_bits']<0 for x in cs if x['groups']),
    'TRUE_CONF_final_gain_bits':cs[-1]['gain_bits'],'support_threshold_is_sole_failure':False,
    'adopted_new_group_model':False,'TRUE_JAMO_equal':True,'native_exclusive_quality_proven':False,'full_OOF':False,
    'parent_R_document_excluded':False,'independent_final_test':False,'single_causal_failure_isolated':False,
    'next_question':'Learn sharing at partial conditional output nodes, after CFOR/B114, B105-107 and B117 source comparison; no same-path knob repair',
    'redteam':'Same continuous read-only agent; fallback, effective partition count, rare support and equivalence requirements applied before run',
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,'report':str(report)})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
prefix=('# B125 최신 상태 ·2026-10-07\n\n'
    '관계 출력count 집합합치기 자연실행·독립감사 완료. TRUE/JAMO 23종→19집합,4합치기. '
    'PROP 문서제외 공통장부 대비+1249.273bit지만 CONF 모든분할 약−703bit,지원과원시이득관문동시실패. '
    'NONE 복귀,NO_GAIN_IN_GROUP_MERGE_SCOPE. MERGE6.380669877,기존B1246.377017977.\n\n'
    '다음은 전체glyph법칙 대신 일부 조건부출력노드에서 학습 공유가 필요한지 묻는 설계이며 '
    'CFOR/B114·B105~107·B117 계보를 먼저 대조. 확정원인·고유성·비용우위 아님. '
    '①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성.\n\n'
    '근거: GLIM_관계장부_집합합치기_B125_결과와전이실패_2026-10-07.md\n\n').encode('utf-8')
assert not old.startswith(prefix);road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.py'))+list(H.glob('*.md'))+[report]:
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
save(H/'CLOSURE.json',{'schema':'glim.b125.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE','files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'registered_status':r['status'],'new_natural_model_quality_evidence':True,'independent_final_quality_proof':False})
for row in load(H/'CLOSURE.json')['files']:assert sha(row['path'])==row['sha256']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<64*1024**2
print(json.dumps({'status':r['status'],'audit':audit['status'],'child_seconds':seconds,'peak_bytes':peak,'artifact_bytes':size,'closure_files':len(files),'goal':'active'}))
