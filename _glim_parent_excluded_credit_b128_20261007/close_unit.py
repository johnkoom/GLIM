"""Close verified B128 artifacts; retain the unchanged full research goal."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
r=load(H/'RESULT.json');au=load(H/'AUDIT.json');m=load(H/'MODEL.json');birth=load(H/'BIRTHS.json');cf=load(H/'CONFIRMATION.json')
assert r['status']=='NO_GAIN_IN_PARENT_EXCLUDED_CREDIT_SCOPE' and not r['quality_gate'] and au['status']=='PASS'
assert r['primary']==34 and r['equivalent_JAMO_reference_excluded']==42 and len(r['references'])==41
assert au['credit_parent_fits_checked']==6 and au['parent_count_cells_checked']==120094 and au['excluded_prior_values_checked']==42672
assert au['parent_prior_max_logerror']==0 and au['max_logprob_error']==0 and not au['full_OOF']
fits=load(H/'CREDIT_PARENT_FITS.json');assert len(fits)==6
for f in fits:assert f['heldout_doc'] not in f['fit_doc_ids'] and sha(H/f['parent_file'])==f['parent_sha256']
for mode in ('M','D'):
    whole=m['RLOO_'+mode+'_WHOLE_TRUE'];partial=m['RLOO_'+mode+'_PARTIAL_TRUE']
    assert whole['groups'][1:]==partial['groups'] and whole['hist'][1:]==partial['hist']
    assert whole=={**m['RLOO_'+mode+'_WHOLE_JAMO'],'kind':'TRUE'}
assert m['RLOO_D_WHOLE_TRUE']['groups']==[16641,11075602,240421604]
assert all(v['field'] is None for k,v in m.items() if k.endswith('_SHUFFLE'))
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(w)==2 and [x['script'] for x in w]==['run.py','audit.py']
assert all(x['exit_code']==0 and x['stopped_for'] is None for x in w)
seconds=sum(x['seconds'] for x in w);assert seconds<60
peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
prior=load(ROOT/'_glim_sparse_relation_write_b127_20261007'/'COST.json')['B119_through_B127_measured_child_seconds']
save('COST.json',{'schema':'glim.b128.cost.v1','main_seconds':w[0]['seconds'],'audit_seconds':w[1]['seconds'],
    'total_child_seconds':seconds,'total_child_limit_seconds':60,'peak_measured_bytes':peak,'memory_limit_bytes':256*1024**2,
    'artifact_limit_bytes':64*1024**2,'credit_parent_fit_save_reload_prior_seconds_included_in_main':sum(f['seconds'] for f in fits),
    'natural_execution_failures':0,'main_reruns':0,'audit_reruns':0,'learning_source_revisions_after_first_lock':0,
    'B119_through_B128_measured_child_seconds':prior+seconds,'preparation_reporting_redteam_walltime_measured':False,
    'whole_LM_or_energy_cost_measured':False})
report=ROOT/'GLIM_부모문서제외_B128_관계변화와품질한계_결과_2026-10-07.md'
node=next(x for x in cf['TRUE']['D']['node_bank'] if x['field']=='C' and x['mask']==16641)
assert node['rejection_reasons']==['NODE_GAIN_BELOW_PENALTY']
save('DECISION.json',{'schema':'glim.b128.decision.v1','unit_execution_status':'COMPLETE','previous_goal_turn_classification':'progress',
    'registered_status':r['status'],'audit_status':au['status'],'parent_exclusion_changed_learned_groups':True,
    'new_credit_parent_fits':6,'new_deployment_parent_fits':0,'full_OOF':False,'independent_final_test':False,
    'matched_D_PARTIAL_development_improvement_bpc':r['bpc'][22]-r['bpc'][34],
    'D_PARTIAL_minus_strong_SEPARATE_C_bpc':r['bpc'][34]-r['bpc'][7],
    'D_WHOLE_minus_strong_SEPARATE_C_bpc':r['bpc'][33]-r['bpc'][7],
    'M_C_PROP_raw_path_gain_bits':birth['TRUE']['M']['C']['states'][-1]['doc_excluded_score']-birth['TRUE']['M']['C']['states'][0]['doc_excluded_score'],
    'D_C_PROP_raw_path_gain_bits':birth['TRUE']['D']['C']['states'][-1]['doc_excluded_score']-birth['TRUE']['D']['C']['states'][0]['doc_excluded_score'],
    'fixed_deployed_count_identity_verified':True,'D_group16641_return_to_pool_loss_bits':r['bits'][34]-r['bits'][33],
    'D_group16641_CONF_rejected_only_for_node_penalty':True,'previous_stall_single_cause_proven':False,
    'native_exclusive_quality_proven':False,'TRUE_JAMO_equal':True,'whole_quality_adoption_proven':False,
    'next_question':'Read frozen predictions/counts: locate sharing loss by native coda group, document and output before proposing difference-preserving sharing',
    'redteam':'Same continuous read-only agent verified registered verdict, matched-arm effect, scope and fixed deployed group removal',
    'report_draft_language_cleanup_before_first_lock':True,'natural_code_or_results_changed_during_reporting':False,
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','ultimate_goal_percent':0,'report':str(report)})
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md';old=road.read_bytes()
prefix=('# B128 최신 상태 · 2026-10-07\n\n'
    '부모 빈도와 R/H/C/CV prior까지 평가 문서를 제외한 관계 학습 진단을 완료했다. '
    '새 부모6개와 새12모델을 독립 검산했다. 부분 기록 BPC6.373184390→6.367553253, '
    '최강 종성별 초성 기준6.360170612는 못 이겼다. NO_GAIN_IN_PARENT_EXCLUDED_CREDIT_SCOPE.\n\n'
    '다음은 동결 예측·count에서 공유 손실의 집합·문서·출력 분포를 확인한다. '
    '이를 근거로 차이를 보존한 공유를 기존 residual/backoff 구현과 대조한다. '
    '벌점·지원 수리나 사후 주모델 교체는 하지 않았다. '
    '①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL 활성.\n\n'
    '근거: GLIM_부모문서제외_B128_관계변화와품질한계_결과_2026-10-07.md\n\n').encode('utf-8')
assert not old.startswith(prefix);road.write_bytes(prefix+old);assert road.read_bytes()[len(prefix):]==old
for p in list(H.glob('*.py'))+list(H.glob('*.md'))+list(H.glob('*.in'))+[report]:
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
files=[p for p in sorted(H.iterdir()) if p.is_file() and p.name!='CLOSURE.json']+[report]
save('CLOSURE.json',{'schema':'glim.b128.closure.v1','status':'UNIT_COMPLETE_GOAL_ACTIVE',
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'roadmap':{'path':str(road),'sha256_at_close':sha(road),'prior_body_sha256':hashlib.sha256(old).hexdigest(),'prior_body_preserved':True},
    'registered_status':r['status'],'independent_final_quality_proof':False,'final_authored_language_check':'PASS'})
for row in load(H/'CLOSURE.json')['files']:assert sha(row['path'])==row['sha256']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<64*1024**2
print(json.dumps({'status':r['status'],'audit':au['status'],'child_seconds':seconds,'peak_bytes':peak,'artifact_bytes':size,'closure_files':len(files),'goal':'active'}))
