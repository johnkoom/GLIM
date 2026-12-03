"""Close a time-limited diagnostic without inventing a quality result."""
from pathlib import Path
import hashlib,json

H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=H/name;assert not p.exists();p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write(path,text):
    assert not path.exists();assert not any('\u3400'<=ch<='\u9fff' or '\u3040'<=ch<='\u30ff' or ch=='\u3002' for ch in text)
    path.write_text(text,encoding='utf-8')

lock=load(H/'LOCK.json')
for x in lock['files']:assert sha(x['path'])==x['sha256'],x['path']
for p in H.glob('LOCK_SUPPLEMENT_*.json'):
    s=load(p);assert s['original_lock_sha256']==sha(H/'LOCK.json')
    for x in s['files']:assert sha(x['path'])==x['sha256']
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(w)==2 and w[0]['script']=='run.py' and w[0]['stopped_for']=='TIME_LIMIT'
assert w[1]['script']=='audit_partial.py' and w[1]['exit_code']==0 and w[1]['stopped_for'] is None
assert not (H/'RESULT.json').exists() and not (H/'PREDICTIONS.npz').exists() and not (H/'AUDIT.json').exists()
a=load(H/'AUDIT_PARTIAL.json');assert a['status']=='PASS_SCOPE_ONLY' and not a['full_requested_audit_complete']
model=load(H/'MODEL.json');props=load(H/'PROPOSALS.json')
assert sha(H/'MODEL.json')==a['model_sha256']==load(H/'MODEL_FREEZE.json')['model_sha256']
metadata={}
for name,forest in model.items():
    rows=a['selected_condition_usage'][name];nodes=forest['nodes'];bank=nodes[0]['conditions']
    assert all(n['conditions']==bank and n['kind']==nodes[0]['kind'] for n in nodes)
    selected={json.dumps(p,ensure_ascii=False) for row in rows for p in row['conditions_used']}
    items=[props[name]] if name=='WHOLE_V' else props[name]
    metadata[name]={'trained_fit_units':sum(p is not None for p in items),
        'bank_size':len(bank),'output_coordinates':19,'identical_condition_banks':True,
        'split_output_coordinates':sum(bool(row['conditions_used']) for row in rows),
        'independently_learned_split_trees':int(bool(rows[0]['conditions_used'])) if name=='WHOLE_V' else sum(bool(row['conditions_used']) for row in rows),
        'RELATION_condition_occurrences':sum(row['RELATION_conditions'] for row in rows),
        'unique_selected_predicates':len(selected),'full_bank_passes_in_current_read':19,
        'condition_slots_in_current_read':19*len(bank),
        'PROP_selected_gain_vs_root_only':sum(p['PROP_loss_root']-p['PROP_loss_tree'] for p in items if p),
        'split_evaluations':sum(p['split_evaluations'] for p in items if p),
        'field_loss_evaluations':sum(p['field_loss_evaluations'] for p in items if p)}
assert sum(x['trained_fit_units'] for x in metadata.values())==a['natural_fit_units_replayed']==77
assert sum(x['split_evaluations'] for x in metadata.values())==a['proposal_splits_checked']==23311
assert sum(x['field_loss_evaluations'] for x in metadata.values())==a['proposal_field_losses_checked']==65412
def true_form(m):return {**m,'kind':'TRUE','nodes':[{**n,'kind':'TRUE'} for n in m['nodes']]}
assert true_form(model['PREFIX_REL_TRUE'])==true_form(model['PREFIX_REL_JAMO'])
assert metadata['PREFIX_REL_TRUE']['RELATION_condition_occurrences']==4
assert metadata['PREFIX_REL_TRUE']['unique_selected_predicates']==15
total=sum(x['seconds'] for x in w);peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
assert total<60 and peak<=268435456
previous=load(ROOT/'_glim_frozen_conf_credit_b136_20261007'/'COST.json')
cost={'schema':'glim.b137.cost.v1','main_seconds':w[0]['seconds'],'audit_seconds':w[1]['seconds'],
    'total_child_seconds':total,'total_child_limit_seconds':60,'main_limit_seconds':30,'audit_limit_seconds':30,
    'peak_measured_bytes':peak,'memory_limit_bytes':268435456,'artifact_limit_bytes':67108864,
    'main_attempts':1,'audit_attempts':1,'child_failures':1,'cap_stops':1,'cap_retries':0,
    'original_main_source_modified_after_lock':False,'original_full_audit_source_modified_after_lock':False,
    'production_new_parent_fits':0,'independent_PROP_parent_reconstructions':1,
    'production_natural_fit_units':77,'audit_natural_fit_units_replayed':77,
    'production_fixed_SOURCE_count_reconstructions':1,'audit_fixed_SOURCE_count_reconstructions':1,
    'CONF_model_score_saved':False,'new_adoptions':0,'B_scored':False,
    'model_json_bytes':(H/'MODEL.json').stat().st_size,'proposal_json_bytes':(H/'PROPOSALS.json').stat().st_size,
    'B119_through_B137_measured_child_seconds':previous['B119_through_B136_measured_child_seconds']+total,
    'preparation_reporting_redteam_walltime_measured':False,'whole_LM_or_energy_cost_measured':False}
save('COST.json',cost)
analysis={'schema':'glim.b137.analysis.v1','scientific_verdict':'INCONCLUSIVE_EXECUTION_BUDGET',
    'observed':'All 77 fit units and frozen counts exist and were independently replayed. No CONF predictions or quality score were saved.',
    'trained_model_metadata':metadata,'TRUE_JAMO_independently_replayed_models_equal':True,
    'static_read_redundancy_verified':True,'read_redundancy_main_timeout_causal_share_measured':False,
    'read_redundancy_removal_speedup_measured':False,'selected_PROP_relations_CONF_utility_measured':False,
    'quality_failure_proven':False,'full_CONF_score_or_dense_audit_completed':False,
    'next_decision':'Use shared input predicates as a required Read design in the next candidate bundle. Do not rerun the capped B137 main or retune its forest.',
    'same_scope_natural_retry_started':False,'new_followup_execution_started':False}
save('ANALYSIS.json',analysis)
write(H/'REDTEAM_POSTRUN.md','''# B137 실행 후 연속 레드팀 검토

같은 읽기 전용 레드팀을 재사용했다. 새 에이전트·레드팀 실행·파일 수정은 없다.

판정은 부분 구조 감사 PASS_SCOPE_ONLY이며 자연 성능은 INCONCLUSIVE_EXECUTION_BUDGET이다. 품질 실패나 관계 원리의 불가능성으로 해석하면 틀리다.

원 LOCK807파일과 보충 LOCK 해시가 일치했다. 본 실행1회·부분 감사1회,합46.994236초다. 원본 생산·전체 감사 코드는 보존됐다. 77학습단위·23311split·65412field-loss·동결count·모델해시·SOURCE count를 재생했다. CONF 부모prior는 확인했지만 CONF 모델확률·전체점수·dense 검사는0이다. RESULT와 예측파일은 없다.

TRUE19C 중12C가 입력 분할을 갖고 RELATION 조건 출현은4개다. 이전 어절의 단항 조건도 썼다. PROP에서 선택된 구조의 사실이며 확인자료의 유용성은 미확인이다. WHOLE_V의19개 출력좌표는 한 공통트리를 반복 표시한 것으로 독립19트리 학습이 아니다.

matrix_for 캐시는 호출 내부에만 있다. 같은kind의 전체 조건은행을 출력노드마다 다시 읽는 중복 계산은 코드에서 확인됐다. TIME_LIMIT의 주원인인지와 제거 후 완주는 측정하지 않았다.

MODEL_FREEZE 뒤의 산출물만으로 CONF 채점이 전혀 시작되지 않았다고 단정하지 않는다. 확인 예측·점수가 저장되지 않았고 성능을 검산하지 못했다는 표현을 쓴다.
''')
write(H/'NEXT_REQUIREMENTS.md','''# B137 뒤의 판단과 다음 묶음 조건

단계②의 남은 관문은 자연 관계의 동결 예측 개선과 새 단어군·문서 재현이다. 이번 후보의 자연 품질 판정은 시간 중단 때문에 부족하다. 무이득 후보로 폐기하지 않으며 같은 본 실행을 다시 시작하거나 시간을 늘리지 않는다.

다음 후보의 Read는 입력어절 주소와 필요한 조건을 입력당 한 번 만들어 여러 출력부분이 함께 읽도록 설계한다. 동결 뒤 쓰지 않는299조건 전체를19회 계산하는 경로를 유지하지 않는다. 조건 공유 전후의 합법 후보 경로·count·확률 동일성과 실제 총비용은 검증해야 한다. 조건 슬롯 수 감소를 속도 측정으로 바꾸지 않는다.

이 실행부 변경은 문맥 관계 학습의 성능 성공이 아니다. 다음 후보 묶음은 학습·평가의 실제 전체 실행을 확보하고,질문을 판별하는 결과에 따라 동결 후보의 새 단어군·문서 확인 또는 관계의 학습 상태·공유 단위 수정으로 이동한다. 같은 조건은행·깊이·V출력 forest의 작은 수리만 이어가지 않는다.

후속 자료·대조·예산·종료 계약은 아직 없고 후속 실행도0이다. 기존 GOAL의 GPU·교사·봉인·보호자료 제한을 유지한다. B137의 기존 원문·모델·잠금·중단 기록은 보존한다.
''')
report=ROOT/'GLIM_출력별관계_B137_시간중단과동결학습검산_2026-10-08.md'
table='\n'.join('| '+name+' | '+str(x['trained_fit_units'])+' | '+str(x['independently_learned_split_trees'])+' | '+str(x['RELATION_condition_occurrences'])+' | '+str(x['unique_selected_predicates'])+' |' for name,x in metadata.items())
text=f'''# B137 출력 부분별 관계 학습: 시간 중단과 부분 검산

2026-10-08. 자연 성능 판정은 **INCONCLUSIVE_EXECUTION_BUDGET**이다. 학습한 모델은 동결됐지만 본 실행이30초 한도에서 멈춰 확인 예측·점수가 저장되지 않았다. **부분 학습 구조 감사만 PASS_SCOPE_ONLY**다. 등록 품질 관문 통과·무이득·새 문서 전이·단계② 완료로 판정하지 않는다.

## 글림비트와 LM에서의 역할

입력 두 완료어절의 canonical 주소와 후보 출력C의 부분주소를 함께 써서 출력마다 다른 입력 공유집합을 배우는 진단이다. V분포를 조절하고 기존C/T/Han질량은 유지한다. 한 공통 입력트리에서 출력별 상충을 함께 평균하는 제약을 줄이는 것이 기대 장점이다. 실제 품질과 비트 총비용의 이점은 아직 측정하지 못했다.

가장 가까운 GLIM4 출력 문법노드별 bit forest 원리는 재사용했다. 기존1M의 PASS와 estimated char6.846205128은 과거 결과 범위에서 보존한다. 이번은 완료어절 조건·21항V분포·문서 제외 전체Q손실로 바꿨다. per-output forest 자체를 첫 발명으로 부르지 않는다.

## 확인한 것과 확인하지 못한 것

독립 Unicode·Counter 검산이77학습단위,23311분기 평가,65412출력필드 손실 평가와 동결 빈도표를 모두 재생했다. 모델 SHA와 고정 SOURCE count도 같다. 전체20694원문 기호를 읽고 CONF 부모prior10026행을 검증했지만 **CONF 모델확률·전체점수·dense 감사는0**이다. 원래 전체 감사는 완료하지 못했다.

| 모델 | 학습 단위 | 독립 학습된 분할 트리 | RELATION 출현 | 고유 사용 조건 |
|---|---:|---:|---:|---:|
{table}

주 후보는19개C 중12개에 입력분할이 있고 두 어절을 비교하는 관계조건4개를 선택했다. 이 선택은 PROP에서의 사실이며 새로운 문서에 유용하다는 증거가 아니다. WHOLE_V는 공통트리1개를19개 출력좌표에 반복 표시한다. 독립19트리로 세지 않는다. TRUE/JAMO의 독립 재생 모델은 같으며 예측 동률은 검산하지 못했다.

생산 Read는 같은 입력에서299개 조건은행을19개 출력노드마다 다시 계산한다. 주 후보에서 쓰는 고유 조건은15개다. 코드의 중복 계산은 확인했지만 중단시간 중 얼마를 차지하는지와 공유 후 속도는 미측정이다. 5681조건 슬롯과15고유조건의 차이를 실측 속도 향상으로 표현하지 않는다.

## 실행과 비용

- 본 실행: {cost['main_seconds']:.9f}초, TIME_LIMIT. 학습·동결 산출물 보존,본 재실행0.
- 부분 감사: {cost['audit_seconds']:.9f}초, 정상 완료. 원본 전체 감사 코드와 보충 잠금 보존.
- 실패 포함 총 자식시간: {total:.9f}초/60초. 최대 계측 메모리: {peak:,}바이트/268435456바이트.
- 모델JSON {cost['model_json_bytes']:,}바이트,탐색 제안JSON {cost['proposal_json_bytes']:,}바이트. 모든5학습모델과 중복 조건은행을 포함한 파일 크기이며 일반 LM의 총배포 저장량은 아니다.
- B119~B137 계측 자식시간 합: {cost['B119_through_B137_measured_child_seconds']:.9f}초. 준비·보고·레드팀 벽시계와 전력·전체LM비용은 미측정이다.

B자료 구성·채점·보호평가·GPU·외부모델·교사·새자료·채택은0이다. 이미 노출된 A13개발자료만 썼다. GOAL 개정은 과거 원본의 정확한 해시로 대조했고 과거 LOCK·결과·판정은 수정하지 않았다. 같은 레드팀의 사전·사후 읽기 검토가 완료됐다.

## 다음 판단과 순차 단계

같은 본 실행을 재시작하거나 시간·문턱·조건표를 사후 수리하지 않는다. 다음 후보의 실행부에는 입력조건을 한 번 계산해 출력부분이 공유하는 Read를 포함한다. 그 구현의 동일성과 총비용을 검증한 뒤 학습·예측 개선·새 문서 재현을 연결한다. 이번 중단을 자연 무이득으로 바꾸지 않는다. 후속 실행 계약·후속 실행은 아직 없다.

| 단계 | 체크리스트 | 위치 |
|---|---:|---|
| ① 비트 표현·합법 구조 | 100%(4/4) | 완료 |
| ② 관계 학습·선택 | 83%(5/6) | 현재,새 단어군·문서의 예측 증거 필요 |
| ③ 통합 관계 알고리즘 | 0% | 대기 |
| ④ 구조·연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장성 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |

비율은 체크리스트이며 성능·목표까지의 거리·성공 확률이 아니다. 최종 목표0%·런타임 GOAL활성이다. 이전 GOAL생성은 상태 변경,이번 실험은 동결 학습의 독립 증거와 실행 중단을 남긴 progress다. 목표를 이 진단 범위로 축소하지 않는다.

근거: CONTRACT.md, LOCK.json, MODEL_FREEZE.json, WATCH_01_run.json, WATCH_02_audit_partial.json, AUDIT_PARTIAL.json, ANALYSIS.json, COST.json, REDTEAM_PREEXEC.md, REDTEAM_POSTRUN.md.
'''
write(report,text)
decision={'schema':'glim.b137.decision.v1','unit_execution_status':'TERMINAL_TIME_LIMIT_WITH_PARTIAL_AUDIT',
    'scientific_verdict':'INCONCLUSIVE_EXECUTION_BUDGET','audit_status':'PASS_SCOPE_ONLY',
    'full_requested_audit_complete':False,'CONF_quality_result_saved':False,'production_RESULT_created':False,
    'B135_adoption_verdict_preserved':'NO_GAIN_IN_JOINT_ROLE_STAGE_SCOPE','new_adoptions':0,
    'previous_goal_turn_classification':'progress_runtime_goal_created','configuration_counted_as_research':False,
    'current_goal_turn_classification':'progress','new_authoritative_evidence':'77 fit units and frozen count model independently replayed; main timed out before CONF probabilities were saved.',
    'continuous_redteam_reused':True,'redteam_preexecution_review':'COMPLETE_READ_ONLY','redteam_postrun_review':'COMPLETE_READ_ONLY',
    'new_redteam_agents':0,'native_exclusive_quality_proven':False,'whole_LM_cost_advantage_measured':False,
    'transformer_comparison_executed':False,'B_scored':False,'same_scope_retry_started':False,
    'next_decision':'Shared input-condition Read required in next candidate bundle; original capped main remains terminal.',
    'next_natural_contract_created':False,'next_natural_execution_started':False,'whole_goal_status':'active',
    'stage2_percent':83,'stage2_checklist':'5/6','stage3_through_6':'0 waiting','ultimate_goal_percent':0,'report':str(report)}
save('DECISION.json',decision)
roadmap=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md'
backup=ROOT/(roadmap.name+'.before-b137-20261008.bak');assert not backup.exists();backup.write_bytes(roadmap.read_bytes())
head=f'''# B137 최신 상태 · 2026-10-08

출력C별 입력관계·V분포 학습은 모델동결 뒤 본30초 TIME_LIMIT에서 중단됐다. 확인 예측·점수는 저장되지 않아 INCONCLUSIVE_EXECUTION_BUDGET이다. 같은 본 재실행0. 남은 감사에서77학습단위·23311split·65412field-loss·동결count를 독립 재생해 PASS_SCOPE_ONLY다. CONF 모델품질·dense검사는0이며 전체 감사 미완료다.

주 후보19C 중12C가 입력분할,두 어절 RELATION 출현4개·고유사용조건15개다. PROP 선택의 사실이며 확인자료의 유용성은 미확인이다. 같은299조건은행을19출력에서 다시 읽는 중복은 코드에서 확인했으나 시간중단의 인과 비중·제거후속도는 미측정이다. WHOLE_V는 한 공통트리이며19독립트리가 아니다.

자식시간 본{cost['main_seconds']:.9f}+부분감사{cost['audit_seconds']:.9f}={total:.9f}초/60초,최대메모리{peak}바이트/256MiB다. 기존 레드팀 사전·사후 검토 완료,과거GOAL원본·LOCK·판정 보존. 다음 후보의 Read는 입력조건1회 공유를 요구하며 같은본·조건표·시간 수리는 하지 않는다. 후속 자연계약·실행0. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%·런타임GOAL활성이다.

근거: {report.name}

'''
assert not any('\u3400'<=ch<='\u9fff' or '\u3040'<=ch<='\u30ff' or ch=='\u3002' for ch in head)
roadmap.write_text(head+backup.read_text(encoding='utf-8-sig'),encoding='utf-8')
for x in lock['files']:assert sha(x['path'])==x['sha256'],x['path']
files=[report]+sorted(p for p in H.iterdir() if p.is_file())
closure={'schema':'glim.b137.closure.v1','scientific_verdict':'INCONCLUSIVE_EXECUTION_BUDGET','audit_status':'PASS_SCOPE_ONLY',
    'production_RESULT_absent':True,'CONF_predictions_absent':True,'mutable_roadmap_excluded':True,
    'original_lock_files_verified':len(lock['files']),'artifact_bytes_before_closure':sum(p.stat().st_size for p in H.iterdir() if p.is_file()),
    'files':[{'path':str(p),'sha256':sha(p)} for p in files]}
save('CLOSURE.json',closure)
for x in closure['files']:assert sha(x['path'])==x['sha256']
size=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert size<67108864
print(json.dumps({'verdict':decision['scientific_verdict'],'audit_status':a['status'],'total_child_seconds':total,'peak_bytes':peak,
    'original_lock_files_verified':len(lock['files']),'closure_files_verified':len(files),'artifact_bytes_after_closure':size,'report':str(report)},ensure_ascii=False))
