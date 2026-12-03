"""Close the registered finite synthetic unit from saved evidence only."""
from pathlib import Path
import hashlib, json, shutil
H=Path(__file__).resolve().parent;ROOT=H.parent
PREV=ROOT/'_glim_shared_predicate_read_b138_20261008'
REPORT=ROOT/'GLIM_상대역할학습_B139_고정부모합성결과_2026-10-08.md'
ROADMAP=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write(p,value):
    assert not p.exists(),p
    p.write_text(value,encoding='utf-8')
def verify():
    entries=load(H/'LOCK.json')['files']
    for e in entries:assert sha(e['path'])==e['sha256'],e['path']
    assert len(entries)==889
    return len(entries)
verify()
r=load(H/'RESULT.json');a=load(H/'AUDIT.json')
model=load(H/'MODEL.json')['models']
main=load(H/'WATCH_01_run.json');audit=load(H/'WATCH_02_audit.json')
prep=load(H/'PREP_COST.json');oldcost=load(PREV/'COST.json')
assert r['effect_gate'] and a['status']=='PASS'
assert r['proposed_verdict']=='PASS_RELATIVE_ROLE_LEARNING_IN_FIXED_PARENT_SYNTHETIC_SCOPE'
for w in (main,audit):assert w['exit_code']==0 and w['stopped_for'] is None
assert len(list(H.glob('WATCH_*_START.json')))==2
total=main['seconds']+audit['seconds']
peak=max(w[k] for w in (main,audit) for k in ('peak_working_set_bytes','max_sampled_private_bytes','peak_pagefile_bytes'))
assert total<30 and peak<268435456
base_gain=r['hidden_loss_bits'][0]-r['hidden_loss_bits'][7]
absolute=model['ABSOLUTE_ROLE_JOINT'];relative=model['RELATIVE_ROLE_JOINT']
save('COST.json',{'schema':'glim.b139.cost.v1','main_seconds':main['seconds'],'audit_seconds':audit['seconds'],
    'total_child_seconds':total,'total_child_limit_seconds':30,'main_limit_seconds':15,'audit_limit_seconds':15,
    'peak_measured_bytes':peak,'memory_limit_bytes':268435456,'artifact_limit_bytes':67108864,
    'fixture_preparation_seconds':prep['fixture_preparation_seconds'],
    'child_plus_measured_fixture_preparation_seconds':total+prep['fixture_preparation_seconds'],
    'fixture_parent_provided':True,'training_scalar_fits':210,'main_attempts':1,'audit_attempts':1,
    'child_failures':0,'cap_stops':0,'cap_retries':0,'natural_fits':0,'natural_quality_scores':0,'B_scored':False,
    'B137_through_B139_measured_child_seconds':oldcost['B137_plus_B138_measured_child_seconds']+total,
    'B119_through_B139_measured_child_seconds':oldcost['B119_through_B138_measured_child_seconds']+total,
    'preparation_reporting_redteam_whole_walltime_measured':False,'unmeasured_costs_counted_as_zero':False,
    'whole_LM_or_energy_cost_measured':False,'deployment_parent_role_index_cost_measured':False})
save('ANALYSIS.json',{'schema':'glim.b139.analysis.v1','primary_source_roles':relative['z'],'primary_context_roles':relative['u'],
    'absolute_source_roles':absolute['z'],'absolute_context_roles':absolute['u'],
    'primary_gain_BASE_bits':base_gain,'primary_gain_FROZEN_ABS_bits':r['hidden_loss_bits'][6]-r['hidden_loss_bits'][7],
    'candidate_state':'RELATIVE_ROLE_RECORD_COMPONENT_VALIDATED_SYNTHETIC_ONLY',
    'changing_loss_constant_alone_is_new_mechanism':False,
    'parent_table_fixed_but_context_marginal_not_preserved':True,
    'all_hidden_cells_same_generator_role':True,
    'unknown_input_fallback_implemented':True,'unknown_input_role_assignment_learned':False,
    'unregistered_output_support_implemented':False,'full_natural_LM_implemented':False,
    'relative_program_injected_into_natural_model':False,'native_exclusive_quality_proven':False})
write(H/'REDTEAM_POSTRUN.md','''# B139 사후 읽기 검토

기존 레드팀은 고정 부모 합성 범위의 통과 판정을 바꿀 오류를 찾지 못했다. LOCK889개가 일치한다. 본·감사 각1회,2.1501854초,최대75563008바이트다.

주 후보는 최강 대조 BASE보다62.363253비트 좋고 등록0.8비트 문턱을 넘었다. 상대 우도로 역할까지 선택한 팔이 절대 역할 동결 후 보정한 팔보다 좋다는 해석은 맞다. 생산 복귀159개,전체16셀 Fraction 생성식,210fit의 실제 우도·벌점·gradient·분할·선택·숨긴예측을 독립 검산했다.

생성식이 상대 모델에 맞춰진 결정론적 합성이다. 숨긴 대각은 모두 생성 역할이 같은 조합이다. 자연 역할 발견·다양한 미관측 조합·새 단어·GLIM 고유 품질로 확대하지 않는다. ridge 숫자와 벌점 계수 수를 구분한다.

미등록 입력 기본 복귀는 구현·검산했다. 미구현은 새 입력 역할 배정과 미등록 출력 지원이다. 원시 RESULT의 감사대기 상태를 보존하고 별도 DECISION에서 합성 통과를 확정한다. 자연 채택·단계② 상승 근거는 없다. 레드팀 코드 실행·수정·새 에이전트0이다.
''')
write(H/'NEXT_DESIGN.md','''# 다음 후보의 조건

후보 부품을 유지한다. 단어 평균 출력이 닮았는가 대신 서로 다른 기본표 위에서 같은 조건부 변화가 반복되는가를 역할 기록의 질문으로 삼는다. 새 수학이나 의미 역할을 발견했다고 부르지 않는다.

1. 제공된 부모를 실제 원문 관측으로 학습한 정답 전 부모로 바꿔야 한다. 부모·역할을 학습하는 문서 제외 범위와 source별 기본손실을 함께 기록한다. 상수 손실 제거만을 새 credit으로 세지 않는다.
2. 알려진 주소의 역할 map만으로는 처음 보는 source/context 역할을 줄 수 없다. 기본 복귀는 구현됐지만 역할 배정은 없다. 과거 관측 증거로 역할을 읽는 규칙 또는 구조 조건의 역할 router가 필요하다. 온라인이면 관측 전 예측→관측 뒤 갱신 순서와 동일 대조 갱신을 먼저 명세한다. 단어 형태만으로 의미 역할을 정한다고 가정하지 않는다.
3. B87의 고정 bit shortlist/Fisher 선택과 비교해 실제 우도 credit이 어떤 상태를 바꾸는지 검토한다. B85 class 또는 이미 거절된 조건표의 K/seed/ridge만 바꿔 재실행하지 않는다. 과거 Bayesian trust/역할 조회 계보도 대조한 뒤 구체적 알고리즘을 정한다.
4. 유한2출력을 전 원문·비한글·경계·EOS·미등록 출력까지 확장하는 합법 예측 계약이 필요하다. θ를 단순 주입하지 않는다. BASE/GLOBAL/SOURCE/CONTEXT/ADDITIVE와 같은 fallback·부모·예산을 둔다.
5. 다른 종류의 숨긴 조합과 새 단어군·문서는 별도 동결 검증이 필요하다. 이번 대각 양성을 그 증거로 재사용하지 않는다. 내부 GLIM 구조 기여와 비트 비용은 주소 사용 사실과 분리해 TRUE/JAMO/SHUFFLE/TOKEN 및 총비용으로 검증한다.

다음 자연 후보의 식·계약·실행은 아직 없다. 위 경계를 닫는 설계를 먼저 한다. 단계②83%(5/6),후속0%대기,GOAL 활성 유지다.
''')
rows='\n'.join(f'| {n} | {v:.9f} | {v-r["hidden_loss_bits"][7]:+.9f} |' for n,v in zip(r['models'],r['hidden_loss_bits']))
stages='''| 단계 | 달성률 | 상태 |
|---|---:|---|
| ① 비트 표현·합법 구조 | 100% (4/4) | 완료 |
| ② 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ 통합 관계 알고리즘 | 0% | 대기 |
| ④ 구조·연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장성 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |'''
text=f'''# B139 상대 역할 학습: 고정 부모 합성 결과

**맞음:** 고정 부모 위의 상대 우도로 역할 집단까지 학습한 후보가 합성 숨긴 조합 검사를 통과했다. 판정은 PASS_RELATIVE_ROLE_LEARNING_IN_FIXED_PARENT_SYNTHETIC_SCOPE,독립 AUDIT=PASS다. **틀림:** 이를 자연 관계 발견·GLIM 고유 품질·새 단어 역할 학습·단계②완료로 읽는 것. **미확인:** 실제 관측 부모와 처음 보는 단어·문맥에서도 이득이 남는지다.

## 기록 단위의 변경과 글림의 역할

B85는 절대 후속 공동표로 집단을 배웠고 B86R는 그 집단을 고정한 채 source 부모 위에 odds를 보정했다. 이번은 q=sigmoid(logit(b_source)+theta[role_source,role_context])의 실제 우도로 집단 자체를 선택했다. 기본손실 상수 제거만으로는 선택 순위가 달라지지 않는다. 바뀐 것은 source별 다른 부모를 보유한 모델의 조건부 변화에 맞춰 공유 단위를 선택한 것이다.

주 후보 source/context 역할은 각각 {relative['z']} / {relative['u']}다. 절대 모델은 {absolute['z']} / {absolute['u']}를 골랐다. 여기서 역할은 제공한 두 입력 위치의 반응 집단이며 주어·목적어 의미를 발견한 것이 아니다. 부모 표는 고정했지만 문맥 평균 주변분포까지 보존한 것은 아니다.

canonical GLIM 주소는 순서 있는 입력 단어 정체성·역할 map·합법 출력 식별에 쓰인다. 임베딩을 학습하지 않는다. 내부 구조 조건은 쓰지 않아 주소를 가역적으로 다시 붙여도 같은 모형이다. GLIM의 고유 구조 품질이나 물리적 속도 이득은 미입증이다. B138 공유 Read는 이후 연결 부품이며 이번 scalar 실행에 가져오지 않았다.

## 합성 결과

4source×4context×2출력의 결정론적 count다. 부모 [.25,.25,.75,.75]를 제공했다. 12 FIT셀1200사건에서 적합하고 MODEL을 동결한 뒤 대각4셀400사건 정답을 읽었다. 모든 입력 단어는 FIT에 있다. 숨긴 셀은 모두 같은 생성 역할의 조합이며 일반적인 숨긴 조합 전체를 대표하지 않는다. 자연 자료나 독립 자연 시험이 아니다. bit 값은 이 유한 진단출력 손실이며 원문 BPC가 아니다.

| 모델 | 숨긴 손실, bit | 주 후보가 덜 쓴 bit |
|---|---:|---:|
{rows}

주 후보의 가장 강한 대조는 BASE다. 이득은 {base_gain:.9f}bit로 등록 최소 .002bit/출력×400=.8bit를 넘었다. 절대 역할을 그대로 상대 보정한 대조보다도 낫다. 상대 우도로 공유 단위까지 바꾸는 차이가 제공된 부모와 이 합성에서 작동했다. 실제 조건부 범위·자연 source표의 잡음·새 입력·전체 출력에서의 이득은 아직 검사하지 않았다.

## 대조와 독립 검산

ABS64,RELATIVE64,ADDITIVE64,SOURCE8,CONTEXT8,GLOBAL1,FROZEN_ABS1로 총210개의 최대4계수 적합이다. source/context 각8분할을 전수 확인했다. 같은 ridge1이지만 GLOBAL/SOURCE/CONTEXT는1/2/2개,JOINT/ADDITIVE는4개 theta에 벌점을 준다. 모든 팔의 용량·정규화 강도가 완전히 같다고 부르지 않는다. ADDITIVE는 같은4개 배포theta의 상호작용 제약을 적용했다.

고정 membership 우도는 ridge를 포함해 엄밀 오목하다. 수치 허용차 gradient1e-6와 점수10자리 반올림을 사용했다. 독립 최대 실제 gradient는 {a['max_actual_gradient']:.3e}다. 유한 열거·허용차 안의 고정 역할 최적성을 자연 전체 최적성으로 확대하지 않는다.

감사는 새 core/run을 가져오지 않고 scalar sigmoid·로그우도·직접 gradient·벌점을 재계산했다. 210fit,16셀의 중복 없는 완전 구성/Fraction 생성식,숨긴32확률항,생산 미등록 입력/theta0 복귀159개,10개주소를 확인했다. 점수 최대오차 {a['max_penalized_score_error_nats']:.3e}nat,예측확률 오차0이다. 미등록 입력 기본 복귀는 구현됐고 새 입력 역할 배정과 미등록 출력 지원은 미구현이다.

## 계보·비용·다음 판단

B87은 이미 posterior-prior 상대 증거로 bit 조건을 골랐다. 이번의 차이는 고정 shortlist/Fisher 대용점수 대신 작은 전체 역할 공간과 실제 우도를 사용한 것이다. 상대 선택 자체는 새 발명이 아니다. B125~B132 분포/N/부분질량 공유,GLIM3-254 상대 연관량 대비 학습,GLIM4 bit analogical transport/RPC log-linear,GLIM52A 역할 대비 계보를 보존한다. 가까운 코드도 LOCK에 묶었으며 전 역사 비중복 판정을 하지 않았다.

본 {main['seconds']:.9f}초+감사 {audit['seconds']:.9f}초={total:.9f}초/30초,최대메모리 {peak}바이트/256MiB다. fixture 준비 {prep['fixture_preparation_seconds']:.9f}초는 별도다. 본·감사 각1회,실패·cap·재시도0이다. 자연 학습·자연 점수·B·GPU·teacher·채택0이다. 준비·보고·레드팀 전체 벽시계와 배포 부모·map·색인·전력·전체 LM 비용은 미측정이다. 자식 시간을 전체 연구 비용으로 바꾸지 않는다.

상대 역할 기록 부품을 유지한다. 다음은 실제 관측 부모,정답 전 새 입력 역할 Read,원문 전체 합법 출력의 연결 설계를 검토한다. 이번 parameter/map을 자연 LM에 주입하지 않았다. 같은 class K/seed/ridge 수리로 대체하지 않는다. 다음 자연 식·계약·실행은 아직 없다.

{stages}

달성률은 체크리스트이며 성능·성공확률·목표까지의 거리가 아니다. 선행 완료 전 후속 단계를 올리지 않는다. 최종 목표0%,실행 GOAL 활성이다.

근거: 폴더 CONTRACT/LOCK/TRAIN/HIDDEN/ADDRESS_BOOK/FIT_RECORDS/MODEL/MODEL_FREEZE/RUNTIME_CHECKS/PREDICTIONS/RESULT/AUDIT/WATCH/COST/ANALYSIS/DECISION/REDTEAM/NEXT_DESIGN/CLOSURE. 원시 RESULT의 감사 대기는 보존하고 DECISION에 최종 판정을 기록한다.
'''
write(REPORT,text)
save('DECISION.json',{'schema':'glim.b139.decision.v1','unit_execution_status':'COMPLETE',
    'scientific_verdict':r['proposed_verdict'],'audit_status':'PASS','registered_effect_gate':True,
    'candidate_state':'RELATIVE_ROLE_RECORD_COMPONENT_VALIDATED_SYNTHETIC_ONLY','natural_candidate_adopted':False,
    'previous_goal_turn_classification':'progress','current_goal_turn_classification':'progress',
    'new_authoritative_evidence':'Actual relative-role likelihood selects a different sharing partition and wins the registered fixed-parent synthetic hidden-cell comparison.',
    'continuous_redteam_reused':True,'redteam_preexecution_review':'COMPLETE_READ_ONLY','redteam_postrun_review':'COMPLETE_READ_ONLY','new_redteam_agents':0,
    'natural_quality_scored':False,'unseen_words_tested':False,'hidden_cells_all_same_generator_role':True,
    'unknown_input_fallback_implemented':True,'unknown_input_role_assignment_learned':False,'unregistered_output_support_implemented':False,
    'semantic_role_discovery_proven':False,'native_exclusive_quality_proven':False,'whole_LM_cost_advantage_measured':False,'transformer_comparison_executed':False,
    'new_adoptions':0,'B_scored':False,'B138_forest_quality_route_closed_preserved':True,'B137_TIME_LIMIT_preserved':True,
    'next_decision':'Keep the relative-role record component; design observed-parent, pretarget new-input role Read and full legal-output connection before any natural contract.',
    'next_natural_contract_created':False,'next_natural_execution_started':False,
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','stage3_through_6':'0 waiting','ultimate_goal_percent':0,'report':str(REPORT)})
backup=Path(str(ROADMAP)+'.before-b139-20261008.bak')
assert not backup.exists();shutil.copyfile(ROADMAP,backup)
head=f'''# B139 최신 상태 · 2026-10-08

고정 부모 합성에서 실제 상대 우도로 역할 membership까지 선택한 부품은 PASS_RELATIVE_ROLE_LEARNING_IN_FIXED_PARENT_SYNTHETIC_SCOPE,AUDIT PASS다. 알려진4source/4context의 숨긴 대각4셀400출력에서 BASE보다 {base_gain:.9f}bit 좋았다. 실제 역할반응 map과 절대표 map은 다르게 선택됐다. 제공된 부모·합성 생성식·제공된 입력위치·같은 생성역할 대각에 한정하며 자연/새단어/의미/GLIM고유 이득은 아니다.

210fit기록·실제gradient·분할·16셀생성식·숨긴예측·생산복귀159개 독립검산. 본+감사 {total:.9f}초/30초,최대 {peak}바이트,실패/재시도0. LOCK889개와 기존 사전/사후 읽기 레드팀을 보존한다. B138 품질가지 종료 및 B137 시간중단은 그대로다.

상대 역할 기록 부품을 유지한다. 다음은 실제 관측 부모·정답전 새입력 역할 Read·전체 합법 출력 연결 설계다. 미등록 입력 기본 복귀는 구현했고 새입력 역할배정/미등록출력은 없다. 다음 자연 식·계약·실행0. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%·실행GOAL활성. 아래는 작성시점의 이력이다.

근거: {REPORT.name}

'''
ROADMAP.write_text(head+ROADMAP.read_text(encoding='utf-8-sig'),encoding='utf-8')
verify()
files=sorted([p for p in H.iterdir() if p.is_file() and p.name!='CLOSURE.json']+[REPORT],key=str)
save('CLOSURE.json',{'schema':'glim.b139.closure.v1','lock_files_verified':889,
    'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
    'mutable_roadmap_included':False,'original_RESULT_audit_pending_status_preserved':True})
for e in load(H/'CLOSURE.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
size=sum(p.stat().st_size for p in H.rglob('*') if p.is_file());assert size<67108864
print(json.dumps({'lock_files_verified':889,'closure_files_verified':len(files),'artifact_bytes':size,
                  'total_child_seconds':total,'gain_BASE_bits':base_gain,'goal_status':'active'}))
