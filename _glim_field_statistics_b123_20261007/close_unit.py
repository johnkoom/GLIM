"""Close the exact-cost diagnostic without declaring the research goal achieved."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    assert not Path(p).exists();Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for lock in (H/'LOCK.json',ROOT/'_glim_joint_mask_growth_b122_20261007'/'LOCK.json'):
    for row in load(lock)['files']:assert sha(row['path'])==row['sha256'],row['path']
result=load(H/'RESULT.json');audit=load(H/'AUDIT.json')
assert result['status']=='NO_GAIN_IN_SYNTHETIC_COST_SCOPE' and audit['status']=='PASS_FIXED_SYNTHETIC_COUNTS'
watches=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(watches)==2 and all(w['exit_code']==0 and w['stopped_for'] is None for w in watches)
seconds=sum(w['seconds'] for w in watches);peak=max(max(w['peak_working_set_bytes'],w['max_sampled_private_bytes'],w['peak_pagefile_bytes']) for w in watches)
prior=load(ROOT/'_glim_joint_mask_growth_b122_20261007'/'COST.json')['B119_through_B122_measured_child_seconds']
save(H/'COST.json',{'schema':'glim.b123.cost.v1','main_seconds':watches[0]['seconds'],'audit_seconds':watches[1]['seconds'],
    'total_child_seconds':seconds,'total_child_limit_seconds':60,'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,
    'artifact_limit_bytes':64*1024**2,'failures':0,'main_reruns':0,'B119_through_B123_measured_child_seconds':prior+seconds,
    'cost_gate_includes':'one common codec preparation plus per-repeat encoding, preparation, saving, functional reload, one query bank',
    'common_codec_preparation_remeasured_per_repeat':False,'full_hash_verification_in_gate_timing':False,
    'full_hash_verification_in_main_watch':True,'preparation_reporting_redteam_walltime_measured':False,
    'whole_LM_or_energy_cost_measured':False})
report=ROOT/'GLIM_필드충분통계_B123_정확성과직접비트대조_2026-10-07.md'
save(H/'DECISION.json',{'schema':'glim.b123.decision.v1','unit_execution_status':'COMPLETE',
    'registered_status':result['status'],'count_audit_status':audit['status'],'FIELD_CSR_adopted':False,
    'native_over_matched_JAMO_gate':result['native_over_matched_JAMO_gate'],'natural_learning_or_quality_run':False,
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,
    'novel_GLIM_algorithm_claimed':False,'B122_natural_restart':False,'partial_winner_injected':False,
    'redteam':'Same continuous read-only agent verified exact-count versus cost scope and common codec accounting',
    'next_question':'Use verified packed or vector bit-cache execution in a separately contracted real learning path; full credit/search cost remains unmeasured',
    'report':str(report)})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
prefix=('# B123 최신 상태 ·2026-10-07\n\n'
    '필드 충분통계의 fixed 합성count·CSR·두shard합·합법확률검산PASS. '
    '전체비용은PACKED직접AND보다느리고커서FIELD_CSR미채택,NO_GAIN_IN_SYNTHETIC_COST_SCOPE. '
    '자식누적26.839807초. 자연학습·BPC·B122재시작없음.\n\n'
    '다음설계는검산된packed/Booleancache에서실제학습COUNT·확률·탐색의총비용을확인하는질문이다. '
    '①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성.\n\n'
    '근거: GLIM_필드충분통계_B123_정확성과직접비트대조_2026-10-07.md\n\n').encode('utf-8')
road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.md'))+list(H.glob('*.py'))+[report]:
    s=p.read_text(encoding='utf-8-sig')
    assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
closure={'schema':'glim.b123.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'scientific_status':result['status'],'natural_quality_evidence':False}
save(H/'CLOSURE.json',closure)
for row in closure['files']:assert sha(row['path'])==row['sha256']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<64*1024**2
print(json.dumps({'status':result['status'],'audit':audit['status'],'child_seconds':seconds,'peak_bytes':peak,
    'artifact_bytes':size,'closure_files':len(files),'goal':'active'}))
