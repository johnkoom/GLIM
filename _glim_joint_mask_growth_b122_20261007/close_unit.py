"""Save terminal-unit evidence; not a new experiment or quality evaluation."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,obj:Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for name in ('LOCK.json','PARTIAL_LOCK.json'):
    for row in load(H/name)['files']:assert sha(row['path'])==row['sha256'],row['path']
ws=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(ws)==2 and ws[0]['stopped_for']=='TIME_LIMIT' and ws[1]['exit_code']==0
assert not any((H/p).exists() for p in ['MODEL.json','RESULT.json','PREDICTIONS.npz'])
used=sum(w['seconds'] for w in ws);peak=max(max(w['peak_working_set_bytes'],w['max_sampled_private_bytes'],w['peak_pagefile_bytes']) for w in ws)
prior=load(ROOT/'_glim_cover_learning_b121_20261007'/'COST.json')
cost={'schema':'glim.b122.cost.v1','main_seconds':ws[0]['seconds'],'partial_audit_seconds':ws[1]['seconds'],
    'failed_attempts_included':True,'total_child_seconds':used,'total_child_seconds_limit':60,
    'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,'artifact_limit_bytes':64*1024**2,
    'main_time_limit_stops':1,'main_reruns':0,'full_quality_audit_runs':0,'partial_audit_runs':1,
    'preparation_reporting_redteam_walltime_measured':False,
    'B119_B120_B121_prior_measured_child_seconds':63.13286450004671,
    'B119_through_B122_measured_child_seconds':63.13286450004671+used,
    'scope':'Measured child processes only, including failed main; not total historical GLIM cost'}
report=ROOT/'GLIM_공동손실_마스크성장_B122_시간중단과후속질문_2026-10-07.md'
decision={'schema':'glim.b122.decision.v1','unit_execution_status':'STOPPED_AT_TIME_LIMIT_PARTIAL_AUDIT_COMPLETE',
    'scientific_status':'INCONCLUSIVE','reason':'TIME_LIMIT','original_watch_reason':'TIME_LIMIT',
    'partial_audit_original_reason_label':'SEARCH_CAP','reason_label_correction':'CAUSE_CORRECTION.md',
    'quality_result_exists':False,'complete_model_exists':False,'full_learner_probability_audit_passed':False,
    'partial_integrity_audit_status':load(H/'PARTIAL_AUDIT.json')['status'],
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,
    'independent_final_evaluation':False,'native_quality_advantage_established':False,
    'adopted_complete_model_conditions':None,'partial_predicate_success_claimed':False,
    'main_rerun':False,'resource_cap_raised':False,
    'redteam':'Same continuous read-only agent confirmed TIME_LIMIT correction and partial-only claim boundary',
    'next_question':'Exact shared sufficient-statistics cost before another natural quality run; no partial winner injection',
    'next_run_executed':False,'report':str(report)}
assert not (H/'COST.json').exists() and not (H/'DECISION.json').exists()
save(H/'COST.json',cost);save(H/'DECISION.json',decision)
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';body=road.read_bytes()
prefix=('# B122 최신 상태 ·2026-10-07\n\n'
    '공동 글자 손실로 두 비트 마스크를 성장시키는 진단은 본30초 TIME_LIMIT에서 중단됐다. '
    '완성 모델·조건 이득·예측·BPC가 없어 INCONCLUSIVE/TIME_LIMIT이다. 부분 무결성 감사만 PASS. '
    '실패 포함 자식누적30.217457초, 재실행0. 부분 predicate를 품질 성과로 세지 않는다.\n\n'
    '다음 질문은 동일 조건·확률을 유지하는 충분통계 공유의 총 집계 비용이다. 아직 구현·측정하지 않았다. '
    '①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성.\n\n'
    '근거: GLIM_공동손실_마스크성장_B122_시간중단과후속질문_2026-10-07.md\n\n').encode('utf-8')
road.write_bytes(prefix+body);assert road.read_bytes()[len(prefix):]==body
for p in list(H.glob('*.md'))+[report,road]:
    text=p.read_text(encoding='utf-8-sig')
    if p==road:text=prefix.decode('utf-8')
    assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in text),p
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
closure={'schema':'glim.b122.closure.v1','status':'PARTIAL_UNIT_CLOSED_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'previous_body_sha256':hashlib.sha256(body).hexdigest(),'previous_body_preserved':True},
    'quality_complete':False,'scientific_status':'INCONCLUSIVE/TIME_LIMIT'}
save(H/'CLOSURE.json',closure)
assert sum(p.stat().st_size for p in H.iterdir() if p.is_file())<64*1024**2
for row in closure['files']:assert sha(row['path'])==row['sha256']
print(json.dumps({'status':decision['scientific_status']+'/'+decision['reason'],'child_seconds':used,'peak_bytes':peak,
    'closure_files':len(files),'artifact_bytes':sum(p.stat().st_size for p in H.iterdir() if p.is_file()),'goal':'active'}))
