"""Close B124 without upgrading a bounded signal into the whole goal."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,o):
    assert not p.exists(),p
    p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for lock in (H/'LOCK.json',H/'STRUCTURE_LOCK.json',ROOT/'_glim_joint_mask_growth_b122_20261007'/'LOCK.json'):
    for r in load(lock)['files']:assert sha(r['path'])==r['sha256'],r['path']
r=load(H/'RESULT.json');a=load(H/'AUDIT.json');s=load(H/'STRUCTURE.json')
assert r['status']=='NO_GAIN_IN_DOC_EXCLUDED_GROWTH_SCOPE' and not r['quality_gate'] and a['status']=='PASS'
assert s['B122_partial_condition_same'] and s['coda_ordinals']==[6,15,27]
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(w)==3 and all(x['exit_code']==0 and x['stopped_for'] is None for x in w)
assert sum(x['seconds'] for x in w[1:])<30 and sum(x['seconds'] for x in w)<60
seconds=sum(x['seconds'] for x in w);peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
prior=load(ROOT/'_glim_field_statistics_b123_20261007'/'COST.json')['B119_through_B123_measured_child_seconds']
save(H/'COST.json',{'schema':'glim.b124.cost.v1','main_seconds':w[0]['seconds'],'audit_seconds':w[1]['seconds'],
    'posthoc_structure_seconds':w[2]['seconds'],'audit_phase_total_seconds':sum(x['seconds'] for x in w[1:]),
    'total_child_seconds':seconds,'total_child_limit_seconds':60,'peak_measured_bytes':peak,
    'memory_limit_bytes':256*1024**2,'artifact_limit_bytes':64*1024**2,'failures':0,'main_reruns':0,
    'B119_through_B124_measured_child_seconds':prior+seconds,'preparation_reporting_redteam_walltime_measured':False,
    'whole_LM_or_energy_cost_measured':False})
report=ROOT/'GLIM_문서제외_비트성장_B124_ㅎ종성조건과검증한계_2026-10-07.md'
docgains=[x[4]-x[6] for x in r['doc_bits']]
save(H/'DECISION.json',{'schema':'glim.b124.decision.v1','unit_execution_status':'COMPLETE',
    'registered_status':r['status'],'scientific_interpretation':'LIMITED_SIGNAL_WITH_REGISTERED_QUALITY_GATE_FAILURE',
    'probability_and_search_audit':a['status'],'frozen_structure_interpretation':s['status'],
    'native_condition_CONF_adopted':True,'native_condition_labels':s['coda_labels'],
    'CONF_positive_documents_vs_SHARED':6,'CONF_documents':7,'development_positive_documents_vs_strong_JAMO':sum(x>0 for x in docgains),
    'development_documents':len(docgains),'development_gain_bpc_vs_strong_JAMO':r['bpc'][4]-r['bpc'][6],
    'full_registered_quality_gate':False,'independent_final_test':False,'native_exclusive_quality_proven':False,
    'doc_excluded_credit_causally_isolated':False,'B122_partial_condition_same':True,'B122_quality_restored':False,
    'B122_capped_run_resumed':False,'partial_winner_injected':False,'resource_cap_raised':False,
    'R_document_excluded':False,'full_OOF':False,'whole_goal_status':'active','stage2_percent':83,
    'stage2_checklist':'5/6','ultimate_goal_percent':0,'whole_LM_cost_advantage_measured':False,
    'redteam':'Same continuous read-only agent; source agreement and independent audit are distinct from quality proof',
    'next_question':'Capacity-fair learned structural groups and multi-condition relation use, after nearest historical failure/code comparison',
    'report':str(report)})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
prefix=('# B124 최신 상태 ·2026-10-07\n\n'
    'native 두비트가 자연학습 후 종성 ㄶ·ㅀ·ㅎ을 묶는 것으로 검산됐다. CONF 6/7문서 양성·채택, '
    '개발 BPC 6.377017977. 강한 자모 대조보다 0.001060100 좋지만 등록 0.002 문턱·문서 구간 실패, '
    '개발 자모 대비 2/13문서 양성. 독립 계산감사 PASS, 제한적 양성으로 보존.\n\n'
    '문서 제외 Credit만의 발견은 아님: B122 부분 조건 동일·beam 훈련내/문서제외 순위 동일. '
    '일반 종성 membership으로 동일 표현 가능, native 전용 품질·총비용 미확인. '
    '다음은 공정한 구조집합 학습 대조와 여러 조건 관계 사용의 과거 계보를 먼저 검토.\n\n'
    '①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성. '
    '근거: GLIM_문서제외_비트성장_B124_ㅎ종성조건과검증한계_2026-10-07.md\n\n').encode('utf-8')
assert not old.startswith(prefix);road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.md'))+list(H.glob('*.py'))+[report]:
    t=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in t),p
    if p.suffix=='.py':ast.parse(t,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
closure={'schema':'glim.b124.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'registered_status':r['status'],'scientific_interpretation':'LIMITED_SIGNAL_WITH_REGISTERED_QUALITY_GATE_FAILURE',
    'natural_quality_evidence':True,'independent_final_quality_proof':False}
save(H/'CLOSURE.json',closure)
for row in closure['files']:assert sha(row['path'])==row['sha256']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<64*1024**2
print(json.dumps({'status':r['status'],'audit':a['status'],'child_seconds':seconds,'peak_bytes':peak,
    'artifact_bytes':size,'closure_files':len(files),'goal':'active'}))
