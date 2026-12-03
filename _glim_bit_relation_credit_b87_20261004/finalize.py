import json, hashlib
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parent
def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

r, a, m = [load(H / n) for n in ('RESULT.json', 'AUDIT.json', 'MODEL.json')]
assert r['status'] == 'NO_GAIN_IN_NATIVE_RULE_ROUTING_SCOPE' and a['status'] == 'PASS'
for item in load(H/'LOCK.json')['files']:
    assert sha(item['path']) == item['sha256'], item['path']
for item in load(H/'AUDIT_PATCH_LOCK.json')['files']:
    assert sha(item['path']) == item['sha256'], item['path']
for item in load(R/'_glim_relative_rules_b86r_20261004'/'CLOSURE.json')['artifacts']:
    assert sha(item['path']) == item['sha256'], item['path']
assert sha(H/'MODEL.json') == load(H/'TRAIN_FREEZE.json')['MODEL_sha256']
watches = [load(p) for p in sorted(H.glob('WATCH_*.json')) if '_START' not in p.name]
assert len(watches) == 3 and all(w['exit_code'] == 0 and not w['stopped_for'] for w in watches)
seconds = sum(w['seconds'] for w in watches)
peak = max(max(w['peak_working_set_bytes'], w['max_sampled_private_bytes'], w['peak_pagefile_bytes']) for w in watches)
assert seconds < 120 and peak < 512*1024*1024
report = R/'GLIM_비트조건_관계호출_B87_CPU결과_2026-10-04.md'
table = '\n'.join('| '+name+' | '+f"{s['gain_bits_vs_REF']:+.6f}"+' | '+f"{r['scores']['EVAL'][name]['gain_bits_vs_REF']:+.6f}"+' |' for name,s in r['scores']['HIDDEN'].items())
novel = '\n'.join('| '+name+' | '+f"{r['scores']['HIDDEN'][name]['novel_either_input_gain_bits_vs_REF']:+.6f}"+' | '+f"{r['scores']['EVAL'][name]['novel_either_input_gain_bits_vs_REF']:+.6f}"+' |' for name in ('TRUE_PAIR','TRUE_SOURCE','ADDITIVE_SAME_PAIR','JAMO_SOURCE'))
report.write_text(f'''# B87: 원문 예측 오차에서 직접 배우는 비트 조건 호출

**판정: NO_GAIN_IN_NATIVE_RULE_ROUTING_SCOPE. 실행·최종 감사 완료.** TRUE 두 비트 조건은 SOURCE_EXACT 부모보다 HIDDEN +8.789413bit / EVAL +102.164326bit 좋았다. 그러나 숨긴 입력 조합에서는 같은 조건의 단순 합산 +13.721427bit와 자모 source만 +13.856810bit보다 못했다. 다른 문서의 점추정 1위도 최강 대조 대비 문서 신뢰구간이 0을 포함한다. 이번 범위에서 공동 관계의 추가 우위를 확보하지 못했다. 부모 대비 점추정 개선과 구조 고유성·관계 추가효과의 실패를 구분한다.

## LM 장점과 바꾼 연결

`canonical 단어 비트주소 → 실제 후속 예측 오차로 호출 조건 학습 → 단어별 role 배정표 없이 조건별 후속 규칙 공유 → 새 입력 단어·조합의 전체 어절 예측 → 이후 문맥 축적·통합·native 비용·Transformer 비교`.

B85/B86R의 단어별 고정 class를 예측식에서 없애고 source/context 첫·끝 글자의 실제 비트 조건을 FIT의 후속 오차에서 고른다. 입력 embedding은 없다. 조건문과 log-linear latent-action odds 보정은 범용 부품이다. B29 FIRST/LAST, B30/B31 부모 잔여, B27 XOR 검사는 선행 작업이므로 그것들을 새 발명이라고 하지 않는다. 이번 변화는 이 연결을 129-action wholeword SOURCE_EXACT 위의 호출 학습에 적용한 것이다.

source/context **위치 역할은 이미 제공된다**. 학습한 것은 역할별 비트 조건이며 의미 역할 자체를 발견한 것이 아니다. 원본 CONTRACT의 smoke 문장과 SMOKE.json의 `roles_learned_from_FIT_predicates` 필드는 이보다 넓게 읽으면 잘못이다. 원본 파일은 불변 보존하고 여기서 해석을 정정한다.

## 입력·선택·출력 계약

동일한 B85 FIT8345 / 입력 쌍 통째로 숨긴 HIDDEN2037 / B77 다른25개 개발 문서 EVAL9080행을 사용했다. FIT-only SOURCE_EXACT, 128개 literal word, 합법 geometric NONE charBASE는 동결했다. 이미 노출된 개발 cache이며 독립 최종 평가가 아니다. 새 corpus·보호CAL/TEST/HOLDOUT·GPU·외부 pretrained/teacher·유료 자원은 쓰지 않았다.

두 완료된 strict-Han 어절이 있으면 활성화한다. FIT8270행 / 26문서 / 고정 두 half3744·4526행이다. 모든 대조는 같은 활성화·fallback·부모·원문 분모다. B86R의2051행보다 적용 범위가 넓지만 그 차이를 비트 구조의 독립 인과 이득으로 주장하지 않는다.

각 표현의 각 위치 역할에서 비상수·branch64 이상 조건을 FIT 입력으로 만들고 동일/보수 FIT 분할을 중복 제거한다. 균형 지원순으로12개씩 고정, pair144개를 검사한다. TRUE58bits / 고정 codebook permutation SHUFFLE / Unicode syllable ordinal TOKEN14bits / packed 자모 JAMO15bits는 자기 조건을 독립 선택한다. 같은 최대 탐색·출력 용량이지 실제 후보 빈도·정보·정규화가 완전히 같은 대조는 아니다. FIT 분할 일치가 미래 조건의 동치인 것은 아니다.

Credit은 부모 posterior−prior의 G와 양의 Fisher 대각 대용 H=π(1−π)를 집계한다. 한 half에서 clip(G/(H+4), ±1), 다른 half의 quadratic score를 평가해 두 방향 합계−ln(U+1)로 고른다. 이것은 관측 mixture Hessian이나 실제 미래 우도가 아니다. 부모는 전체 FIT를 사용했으므로 완전 OOF LM도 아니다. 탐색 벌점은 배포 총비용·유의성 보장이 아니다.

자연 TRUE_PAIR는 source 마지막 글자 bit31와 context 마지막 글자 bit49를 선택했다. 각 가족 unary12/pair144 후보가 사전 지원 조건을 통과했다. 이후 실제 전체 어절+경계 관측 mixture 우도와 ridge4로 모든15모델을 적합했다. SAME_PAIR additive는 θ00=b, θ01=b+v, θ10=b+u, θ11=b+u+v이고 JOINT와 같은 네 배포 θ행에 벌점을 적용한다. NONE_MASS는 word/NONE 총량만 바꾸며 scalar 벌점이 전체128 동일 이동과 같지는 않다.

모델·조건을 평가 전에 freeze했다. 숨긴 입력·EVAL로 조건이나 seed/ridge/문턱을 다시 고르지 않았다. 모든 어절·비한글·경계·빈 어절·종료·사전 밖 출력을 포함한다. 사전 밖 word는 고정 charBASE의 NONE 질량만 바뀌므로 신규 단어 조립 학습으로 해석하지 않는다.

## 실제 결과

값은 REF SOURCE_EXACT 대비 절약 bit다. HIDDEN 분모8804 / EVAL40088 직렬화 기호이며 이를 부분 과제 정확도나 강한 LM과의 비교로 바꾸지 않는다.

| 모델 | HIDDEN 이득(bit) | EVAL 이득(bit) |
|---|---:|---:|
{table}

EVAL TRUE_PAIR BPC7.370612979 / 부모7.373161481이다. TRUE_PAIR−동일 조건 ADDITIVE는 HIDDEN −4.932014 / EVAL +7.551882bit. 최강 대조를 bootstrap마다 다시 고른95% 문서 구간은 HIDDEN [−21.032545,+0.118278], EVAL [−30.742735,+18.214925]bit다. 두 분할 모두 하한>0 관문을 통과하지 못한다.

FIT에 없던 source 또는 context **입력 어절** 층은 출력 OOV와 별개다.

| 모델 | 새 입력 HIDDEN 이득(bit) | 새 입력 EVAL 이득(bit) |
|---|---:|---:|
{novel}

이 층에서도 pair의 추가 우위는 없다. 이 전체 점수로 첫·끝 비트나 관계 학습 전부가 불가능하다고 결론 내리지 않는다. 고정 shortlist·대용 선택점수·두 완료 어절·고정 literal 출력/charBASE의 직접 odds 보정 연결에 한정된다.

## 부품 검증·감사·비용

합성4source×4context의 숨긴 입력cell160행에서 FIT가 고른 TRUE_PAIR의 손실5.651111bit, CONST177.987491 / unary260.00593 / additive226.114941bit다. 다른 code 표현의 PAIR도 같은 손실이므로 canonical 고유성 증거가 아니다. source/context 역할은 제공됐고 조건만 학습했다. 22344 합법 음절 descriptor 대조·FULL/MASS/ADDITIVE gradient 검사 통과.

최종 AUDIT PASS. 모든 후보 점수는 학습의 np.add.at와 다른 one-hot matrix 합으로 재계산, 최대차 {a['all_candidate_surrogate_independent_group_sum_max_error']:.9g}. 실제 우도 gradient 수치미분 최대차 {a['actual_wholeword_gradient_finite_difference_max_error']:.9g}; 최종 gradient 최대 {max(x['max_abs_gradient'] for x in a['final_local_stationarity']):.9g}<.001. scalar 정규화·출력 최대차 {a['scalar_normalizer_emission_max_error']:.9g}; 129action 질량 오차 {a['action_mass_max_error']:.9g}; frozen prediction replay0. 원문 loss/BPC·활성화·새 입력 either·최강 대조 재선택CI 검산. source-parent 합법성은 기존 계약 상속이며 이번에 전체 Unicode 출력을 다시 전수 검사한 것이 아니다. shortlist/라우팅의 공통 helper는 상속하므로 모든 구현이 완전히 독립인 감사라고 하지 않는다. 국소 stationarity이며 전역 최적성·미래 분할동치는 미확인이다.

원본 audit.py는 실행하지 않았다. 선택 대용점수를 빠르고 별도 합산 방식으로 확인하는 audit_v2.py와 사전 AUDIT_PATCH_LOCK를 만들었다. scalar 확률은 underflow를 피하는 logdomain 공식으로 비교한다. 모델·선택·판정 문턱은 바꾸지 않았다. 원본 코드/LOCK와 상속 B86R CLOSURE의 모든 artifact hash는 유지했다.

WATCH3회 모두 exit0, smoke3.042450 / main73.496368 / audit16.831242초, 누적 **{seconds:.6f}초/120**, peak **{peak}B/512MiB**, threads1. 모델·선택 이후 새 자연 fit는 없다.

TRUE_PAIR 배포 float64 θ4096B와 predicate2개, 부모 숫자표4239456B가 필요하다. 모든 대조 포함 MODEL JSON802850B이며 이를 단일 모델 배포량으로 세지 않는다. 새 router 단어 membership은0이지만 **실제 input_state는 상속 basis.sources를 호출하며 불필요한 B85 role dictionary 조회도 수행해 버린다**. 따라서 모든 옛 조회 실행 비용을 제거했다는 주장은 틀리다. 부모 source 정확 주소표와 코드 변환·색인·normalizer·임시공간 비용도 남는다. 동일품질 총비용·native 추론시간·전력 우위는 미측정이다.

같은 레드팀 한 명의 최종 검토는 [별도 기록](D:/글림파일들/GLIM_B87_비트조건호출_레드팀_2026-10-04.md)에 보존한다. 역할 발견·dictionary 비용 삭제 과장을 정정하고 현재 무이득 범위를 유지한다.

## 다음 행동과 순차 위치

**맞음:** native 조건 선택·합법 예측·최종 검산을 완료했고 부모 대비 점추정 개선이 있다. **틀림:** 이를 의미 역할 발견·안정된 공동 관계 전이·구조 고유 이득·총비용 절감으로 읽는 것. **미확인:** 더 긴 흐름에서 관계 증거를 축적하고 이후 문맥에서 재호출하는 학습이 이 연결보다 유리한가.

이 가지의 shortlist/비트수/seed/ridge를 조금씩 바꿔 양성을 찾지 않는다. 다음은 원문 흐름의 State/Write/Compose/Read/Credit를 바꾸는 후보를 선행 작업과 대조해 설계한다. 현재는 새 흐름 학습기의 구현·실행·성공을 주장하지 않는다.

| 순차 단계 | 달성률 | 상태 |
|---|---:|---|
| ① 비트 표현·합법 입출력 | 100%(4/4) | 완료 |
| ② 관계 학습·선택 | 83%(5/6) | 현재: 새 입력·문서의 관계 추가효과 미통과 |
| ③ 통합 관계 알고리즘 | 0% | 대기 |
| ④ 구조·연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장성 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |

83%는 동일 가중 체크리스트이며 성능·성공확률·남은 난이도 비율이 아니다. 마지막 자연 전이 관문의 난이도를 이 숫자가 설명하지 못한다. 분야별 구성: 입출력 완료 / 조건 호출·우도·검산 부품 완료 / 자연 관계 추가효과 미통과 / 통합·구조 총비용·확장·Transformer 실측 대기. 목표완성도0%, 원래 목표 활성.

원시 근거: [RESULT](D:/글림파일들/_glim_bit_relation_credit_b87_20261004/RESULT.json), [AUDIT](D:/글림파일들/_glim_bit_relation_credit_b87_20261004/AUDIT.json), [MODEL](D:/글림파일들/_glim_bit_relation_credit_b87_20261004/MODEL.json), [CONTRACT](D:/글림파일들/_glim_bit_relation_credit_b87_20261004/CONTRACT.md).
''', encoding='utf-8')
print('REPORT_WRITTEN', report, 'seconds', seconds, 'peak', peak)
