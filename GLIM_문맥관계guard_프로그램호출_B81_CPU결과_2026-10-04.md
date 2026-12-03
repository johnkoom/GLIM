# B81: 내부 필드 관계별 프로그램 호출

**NO_GAIN_IN_CONTEXT_GUARD_SCOPE, 독립 감사 PASS.** 충분히 학습한 조건부 TRUE는 COUNT보다3.347087bit 나쁘다. 기존 전역 TRUE보다 좋아졌지만, 같은 정규화의 전역 대조가 그 개선을 대부분 재현했다. 이번 guard의 자연 예측 이득은 입증되지 않았다.

## LM 장점과 비트 역할

목표는 여러 단어가 공유하는 내부 구조 관계를 써서 문맥에 맞는 이전 어절을 골라 새 어절 값의 예측 손실을 낮추는 것이다. 완료 canonical packed58 어절 → 직전 두 raw chunk의 LAST 초·중·종성 같음 → guard별 프로그램×source 책임량 → 실제 전체 어절·공백·종료 우도로 연결했다. guard는 정답 전에 읽는다. 비한글이나 빈 chunk를 건너뛰지 않고 NULL로 남긴다.

B77은 전체 word 동일성 RGS로 source/NONE를 골랐고, B79/B80은 내부 필드 결속에서 전역 π 하나를 학습했다. B81은 0..7 내부필드 관계와 NULL8마다 programme/source π를 다르게 학습했다. 관계를 조건으로 한 범용 mixture의 확장이며 새 정보·의미 그 자체·독창적 발명으로 주장하지 않는다. 같은 프로그램을 자모로 재표현한 JAMO는 동일 정보 대조다.

## 고정 조건과 대조

TRAIN26/EVAL25, 최근8 완료 pure-Han source, 189프로그램/81SINGLE, COUNT_ROUTE, BASE/COPY 총질량, 실제 전체 원문40088기호는 B79/B80과 같다. 같은 노출 개발 EVAL이며 독립 최종 확인이 아니다. 모든 학습·수정·freeze는 EVAL 의미 내용 파싱 전에 끝냈다. EVAL로 guard/prior/seed/회차/문턱을 조정하지 않았다.

각 조건부 셀 prior총1, 모델9셀 총9다. 레드팀 지적에 따라 같은 TRUE matching에서 모든 π를 묶은 GUARD_REMOVED9(prior총9)를 추가했다. 정규화 강화와 문맥별 호출을 분리하는 사전 대조다. TRUE_SHUF_GUARD는 matching을 TRUE로 유지하고 guard만 SHUFFLE로 바꿨다. TIME/GLYPH/SINGLE에도 TRUE guard를 제공했다. GLOBAL_TRUE는 B80 frozen prior1의 점수다.

## 실제 결과

양수는 COUNT보다 손실 감소, 음수는 손실 증가다.

| 모델 | 평가 이득(bit) |
|---|---:|
| COUNT_ROUTE | 0 |
| GLOBAL_TRUE(B80) | −6.154126 |
| TRUE | −3.347087 |
| GUARD_REMOVED9 | −3.529533 |
| TIME_ONLY | −7.628259 |
| GLYPH | −2.222570 |
| SINGLE_FIELD | −3.371053 |
| SHUFFLE | −6.295406 |
| TRUE_SHUF_GUARD | −7.847566 |
| JAMO | TRUE와 bitexact |
| TRUE_SWAP | −9.400253 |

TRUE BPC5.825753576, COUNT5.825670083. TRUE TRAIN 이득은 +75.861120bit지만 평가에서는 음수다. TRUE−COUNT 문서95%CI는 [−14.838765,+8.636077]bit, 재표집마다 최강 대조를 다시 고른 CI는 [−14.838765,+1.003478]bit다. 표본 관문만 통과했고 전체·unseen-pool·문서 CI 관문은 실패했다.

기존 prescribed bootstrap으로 frozen 점수를 읽은 부가 진단은 다음과 같다. 주판정·seed·문턱은 바꾸지 않았다.

| TRUE의 추가 이득 대비 | 점 추정(bit) | 문서95%CI(bit) |
|---|---:|---|
| GLOBAL_TRUE | +2.807039 | [−4.629371,+10.562717] |
| GUARD_REMOVED9 | +0.182446 | [−9.096831,+9.131868] |
| TRUE_SHUF_GUARD | +4.500479 | [−2.782650,+12.199371] |
| GLYPH | −1.124517 | [−12.593351,+11.067734] |

GLOBAL_TRUE 대비2.807039bit 개선 중 pooled prior9만으로2.624593bit, 산술적으로93.5004%가 재현된다. 원인의93.5%를 통계적으로 설명한 증거는 아니다. guard의0.182446bit 차이 역시 CI가0을 포함한다.

TRUE의 TRAIN copy-positive guard별 사건수는 [72,10,14,1,49,10,8,3,93]이다. TRUE 모든 셀은 학습 사건이 있고 EVAL의 학습0셀 기여는0이다. SHUFFLE/TRUE_SHUF_GUARD의3·5셀은 TRAIN0으로 prior fallback; EVAL37행이 여기에 들어갔지만 이득은0이다. 빈 셀의 기본 출력으로 조건부 학습 성공을 주장하지 않는다.

## 인증·구현 실패·검산

조건부 셀 tolerance는0.01/9nat, pooled는0.01nat로 실행 전에 고정했다. 모델 전체 정규화 TRAIN 잔여 목적 오차 상계를 합계0.01nat 이하로 요구했다. 독립 원래 expert gradient 재계산의 실제 합계는 TRUE0.001533809, TIME0.001933933, GLYPH0.000662860, SINGLE0.001932073, SHUFFLE0.001047532, JAMO0.001533809, TRUE_SHUF_GUARD0.002508399, pooled0.009808565nat다. EVAL 최적 상계나 성능 상한은 아니다.

총64셀 적합·모든 시도 accepted update890회/1000회, 셀당100회 이내다. 본 실험의 학습 변경은 B80 solver의 tolerance 인자화와 guard별 목적이다. 정확 중복열 합치기/prior 분배·Woodbury 방향·Armijo·양수 유지의 원래 수학을 보존했다.

두 구현 실패를 실제로 재현하고 보존했다.

1. zero-cell이 B80 likelihood builder의 reshape(0,−1)에 들어가 실패했다. archive_v1에 당시 code/LOCK/partial checkpoint/TRACE/WATCH02를 보존했다. B81 wrapper에서 (0,1513) 열 수를 명시하고 실제 builder→prior→fit fallback smoke를 추가했다. B80 원본은 수정하지 않았다.
2. 재개 시 완료 checkpoint를 다시 prior 비율로 복원해 TRUE/JAMO에 최대 상대차9.879e−14가 생겼고 bitexact assertion이 실패했다. archive_v2에 실제 모델·freeze·code·LOCK·WATCH04를 보존했다. 최초 v1 TRUE9 checkpoint와 fresh JAMO9가 전부 bitexact임을 확인해 최초 인증 checkpoint를 회복했다. 원래 전체 TRAIN gap을 재확인한 뒤 인증 π를 정확히 재사용하도록 수정했다. tolerance나 동일성 assertion은 완화하지 않았다. TRACE와 누적 회차도 지우지 않았다.

최종 v3는 인증 checkpoint 재사용·JAMO bitexact·단회 EVAL·독립 감사까지 성공했다. raw Unicode 초·중·종 산술 분해로 모든 guard, 원래 expert gradient로 인증, prior 복원비·trace 단조성·전체 점수·질량·학습0셀·문서CI·관문을 검산했다. 변경 없는 raw parser/native matching/codec은 B80 감사 해시로 재사용했다.

감시한 실험 child7회는 smoke성공3/main실패2/main성공1/audit성공1, 합26.486973초/120초다. 최대 pagefile265826304B/512MiB. 별도 읽기 점수 진단은 모델·평가를 변경하지 않았다. 이 자원 기록은 CPU 실험 비용이며 전체 LM 총비용의 우위가 아니다.

## 판정과 남은 질문

- **맞음:** 내부 필드 관계가 programme/source 호출을 바꾸는 학습·예측 연결은 구현·실행됐다. 충분한 TRAIN 적합과 원래 전체 출력의 합법성은 검산됐다.
- **틀림:** 기존 전역 점수보다 좋아졌다는 이유만으로 문맥별 호출의 효과나 GLIM 구조 우위를 확보했다는 해석. pooled 정규화 대조·COUNT·GLYPH와 문서 CI가 이를 뒷받침하지 않는다.
- **미확인:** 다른 관계 query, 의미 조건, 프로그램 언어가 이득을 내는지. 이 작은 guard의 실패를 모든 조건부 호출·관계학습·GLIM의 불가능성으로 확대하지 않는다.

기존 레드팀 한 명은 이 고정 LAST-field guard 분기를 종료하고 인증·재개 부품을 보존하라고 추천했다. 단순 셀/조건/prior 확대를 다음 발명으로 채택하지 않는다. 다음 설계는 문맥의 관계 query가 실제 source/후속 경쟁을 어떻게 바꾸는지 표현 반례부터 구체화해야 한다. 후속 가설은 아직 구현·실행하지 않았다.

| 순차 단계 | 구성 완성도 | 상태 |
|---|---:|---|
| ① 비트 표현·합법 입출력 | 100% (4/4) | 완료 |
| ② 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ 통합 | 0% | 대기 |
| ④ 구조 연산 | 0% | 대기 |
| ⑤ 일반 예측·확장 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |

이번 분야별 성과는 조건부 Read/Credit 구현과 인증·재개 오류 수정이며, 관계 일반화 품질·소유권·물리적 총비용은 추가 달성 없음. 83%는 구성 체크리스트다. 최종 목표 완성도0%, 원래 goal 활성 유지.

근거: [RESULT.json](D:/글림파일들/_glim_context_guard_b81_20261004/RESULT.json), [AUDIT.json](D:/글림파일들/_glim_context_guard_b81_20261004/AUDIT.json), [COMPARISON_DIAGNOSTIC.json](D:/글림파일들/_glim_context_guard_b81_20261004/COMPARISON_DIAGNOSTIC.json). RESULT SHA256 78ca10f2c95b4c04bc5adda54f3c74cc78ac57ab42a7ee34ec81c2e5e5a9d7d2.
