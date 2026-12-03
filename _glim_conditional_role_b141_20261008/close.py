import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
r=load(H/'RESULT.json');a=load(H/'AUDIT.json');m=load(H/'MODEL.json');assert a['verdict']=='PASS'
assert (H/'REDTEAM_POSTRUN.md').exists()
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(w)==2 and all(x['exit_code']==0 and x['stopped_for'] is None for x in w)
child=sum(x['seconds'] for x in w);assert child<=30
peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
prep=load(H/'PREP_COST.json');quality=r['quality_gate'];verdict=r['proposed_verdict']
primary=m['models']['CONDITIONAL'];profile=m['models']['PROFILE'];absolute=m['models']['ABSOLUTE']
save('DECISION.json',{'verdict':verdict,'audit':'PASS','quality_gate':quality,
    'mechanical_result':'PASS_PARENT_FREE_CONDITIONAL_AND_JOINT_ROLE_FITTING_IN_EXPOSED_SYNTHETIC_SCOPE',
    'provided_parents':False,'inherited_theta':False,'stage2_percent':83,'stage2_checklist':'5/6','stages_3_to_6':'WAIT',
    'goal_unmet':True,'natural_adoption':False,'control_promoted_after_scores':False,'native_exclusive_quality_proven':False,
    'next_action':'Preserve parent-free learned-library contract; design scoped transfer validation before any natural execution.' if quality else
                  'Close registered conditional quality route without retuning; preserve learned-parent/library provenance and matched PROFILE comparison.',
    'B140_closed_route_preserved':True,'B140_bound_inherited':False})
cost={'main_seconds':w[0]['seconds'],'audit_seconds':w[1]['seconds'],'total_child_seconds':child,
      'prepare_seconds':prep['seconds'],'measured_prepare_plus_children_seconds':child+prep['seconds'],
      'peak_measured_bytes':peak,'folder_bytes_before_closure':0,'main_attempts':1,'audit_attempts':1,'cap_retries':0,
      'training_optimizations':310,'fixed_fixture_optimizations':12,'total_numerical_optimizations':322,
      'candidate_partitions':210,'natural_runs':0,'gpu_runs':0,'paid_calls':0,
      'unmeasured_costs':['setup/import before prepare timer','implementation/review/report total cost'],'unmeasured_counted_as_zero':False}
p=H/'COST.json';p.write_text(json.dumps(cost,indent=2)+'\n',encoding='utf-8')
for _ in range(8):
    total=sum(x.stat().st_size for x in H.iterdir() if x.is_file())
    if cost['folder_bytes_before_closure']==total:break
    cost['folder_bytes_before_closure']=total;p.write_text(json.dumps(cost,indent=2)+'\n',encoding='utf-8')
else:raise AssertionError('Cost size convergence')
table='\n'.join(f'| {name} | {r["bpc"][i]:.9f} | {(r["bits"][i]-r["bits"][0])/r["raw_symbols"]:+.9f} |' for i,name in enumerate(r['models']))
report=ROOT/'GLIM_부모소거_공유반응학습_B141_개발합성결과_2026-10-08.md';assert not report.exists()
report.write_text(f'''# B141 부모값 없는 공유 반응 학습

판정은 **{verdict}**, 독립 감사는 PASS다. 등록 품질 문턱은 {'통과' if quality else '미달'}했다. 부모와 반응library를 제공받지 않고 학습하는 경로의 작동과 품질 관문을 분리한다.

## 목표와 바뀐 학습

B139는 제공된 source 부모 위에서 반응과 역할 집단을 배웠다. B140은 동결 반응library의 새 주소 적응이었다. B141은 source 총성공에 조건부해 기본 빈도의 영향을 학습 목적식에서 제거하고, 공유 반응 Δ와 source/context 분할을 실제 조건부 우도로 선택했다. 이후 FIT에서 source절편 α를 다시 추정해 원문 확률을 읽었다. PROFILE 대조는 같은6계수와 같은분할 공간에서 부모와 반응을 일반 우도로 공동 학습했다.

이것은 기존 [조건부 로짓](https://www.statsmodels.org/stable/generated/statsmodels.discrete.conditional_models.ConditionalLogit.html)의 적용이다. [Fisher 비중심 hypergeometric](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nchypergeom_fisher.html) 식을 쓰되 서로 다른 문맥분할의 실제 정답패턴 우도에서는 분자 조합 계수를 더하지 않는다. 분할마다 같은 사건·source별 총수와 성공수를 사용했다. 새 수학이나 GLIM 고유 발명은 아니다.

## 실제 선택과 대조

CONDITIONAL source 분할은 {primary['z']}, context 분할은 {primary['u']}다. Δ는 {primary['delta']}, α는 {primary['alpha']}다. PROFILE 분할은 source {profile['z']}, context {profile['u']}다. ABSOLUTE 분할은 source {absolute['z']}, context {absolute['u']}다. source와 context는 이미 FIT에 있던4주소씩이다. 학습된 분할을 새 단어의 의미 역할 발견으로 세지 않는다.

| 예측기 | 개발 원문 BPC | CONDITIONAL 대비 이득 BPC |
|---|---:|---:|
{table}

등록 문턱은 CONDITIONAL이 모든8대조보다 .002BPC 이상 좋아야 한다. PROFILE을 사후 주후보로 승격하지 않는다. 조건부와 PROFILE은 같은 최종α 벌점을 쓰지만 조건부 목적식과 공동 학습 절차가 다르다. 모든 차이를 conditioning 하나의 인과 효과로 단정하지 않는다.

B139의 이미 노출된 FIT1200문서를 다시 원문으로 파싱했다. HIDDEN400문서는 현재 모델을 동결한 뒤 재생했다. 이미 본 자료라는 노출 상태는 유지한다. 전체 {r['raw_symbols']}기호·{r['word_events']}어절과 공백·EOS를 채점했다. 새 독립 평가·자연 문서·정적 새 단어 검사가 아니다. 이 BPC는 Unicode scalar와 EOS를 분모로 한다.

## 검산과 GLIM 역할

source/context/literal의 정수 count는 canonical GLIM 가역 주소로 연결된다. 학습된 클래스와 scalar 확률계수를 Read에 쓴다. 의미embedding은 없지만 주소만 쓴 사실을 내부 비트구조 이점으로 주장하지 않는다. 현재 내부 glyph구조에 대한 TRUE/SHUFFLE/JAMO 품질 기여는 검사하지 않았다.

독립 감사는 core를 import하지 않았다. 정확한 정수 조합에서 조건부 목적식과 gradient를 재계산했다. conditional scalar {a['conditional_scalar_stationarity_checks']}개, 일반우도 모형 {a['joint_multiscalar_checks']}개, α복원 {a['alpha_restore_checks']}개를 확인했다. Δ=0 기준점의 분할 불변성, 정보 없는 경우, 세 절편 값의 실제 패턴 {a['intercept_elimination_pattern_checks']}개를 검사했다. 빈 source와 성공0·실패0 αfixture는 생산 함수를 직접 사용했다.

생산 prefix와 다음기호 값을 실제 원문 {a['production_raw_events_compared']}사건에서 위치별 대조했다. fallback225조회와 합법 prefix15fixture도 확인했다. 전체 Unicode 확률은 공통 G의 해석적 질량과 fixture로 검증했으며 모든 분포의 수치 전수검사가 아니다. Compose는 원시 count 덧셈이다. 조건부 우도 자체는 블록 합성 후 다시 계산해야 하며 가법성을 주장하지 않는다. B140의 주소별1bit 경계는 이 batch학습기에 승계하지 않았다.

## 비용과 다음 판단

본 {w[0]['seconds']:.9f}초, 감사 {w[1]['seconds']:.9f}초, 합 {child:.9f}/30초다. prepare 저장값 {prep['seconds']:.9f}초를 더한 측정 합은 {child+prep['seconds']:.9f}초다. 최대 메모리 {peak}바이트다. 실험 폴더는 closure전 {total}바이트다. main/audit 각1회이며 중단·오류·cap재시도0이다. 학습310최적화와 고정fixture12최적화 총322회를 모두 계상했다. GPU·유료·자연 실행0이다. 준비 import 일부와 구현·레드팀·보고의 총비용은 미측정이며0으로 세지 않는다.

{'학습된 부모와 반응library의 계약을 보존한다. 자연 전이와 새 단어군 계약은 별도로 필요하며 자동 채택·실행으로 바꾸지 않는다.' if quality else '현재 조건부 선택 경로의 등록 품질은 실패로 닫는다. ridge·자료·분할 수를 조정해 재시도하지 않는다. 부모값 없이 반응과 분할을 학습한 계약, 실제α복원, 더 강한 PROFILE 대조를 보존한다. 이것을 같은 설정의 자연 실행 승인으로 바꾸지 않는다.'}

## 순차 단계도

| 순서 | 단계 | 체크리스트 달성율 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 구조 | 100% (4/4) | 완료 |
| ② | 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |

83%는 체크리스트이며 성능·성공 확률·목표 거리로 해석하지 않는다. 단계②의 남은 증거는 자연 관계 발견·선택의 이득을 처음 보는 단어군·문서에서 재현하는 것이다. 최종 목표는 미달성이고 실행 GOAL은 계속 활성이다.
''',encoding='utf-8')
files=[{'path':str(x),'sha256':sha(x)} for x in sorted(H.iterdir()) if x.is_file()]+[{'path':str(report),'sha256':sha(report)}]
save('CLOSURE.json',{'schema':'glim.b141.closure.v1','verdict':verdict,'files':files,'roadmap_excluded_mutable':True})
for e in load(H/'CLOSURE.json')['files']:assert sha(e['path'])==e['sha256']
size=sum(x.stat().st_size for x in H.iterdir() if x.is_file());assert size<=64*1024**2
print(json.dumps({'verdict':verdict,'LOCK_files':len(load(H/'LOCK.json')['files']),'CLOSURE_files':len(files),'child_seconds':child,'folder_bytes':size,'stage2_percent':83}))
