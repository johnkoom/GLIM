# GLIM4-P 연속 이론탐색 64차 — 파라미터와 장부 비용 분리

작성일: 2026-08-29  
상태: `RUNTIME_LEDGER_ALLOWED__PARAMETER_REDUCTION_POSSIBLE__QUERY_BIRTH_UNSOLVED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_64
```

## 사용자 지적 판정

```text
"비벡터면 장부가 커질 수밖에 있다"               = 틀림
"정확한 임의 관계를 보존하면 총 기억이 커져야 한다" = 맞음
"큰 임시 장부로 학습 파라미터를 크게 줄일 수 있다"  = 맞음
"파라미터만 작으면 전체 효율도 우수하다"            = 미확인
```

58차 정보하한은 학습 파라미터 수만 제한하지 않는다. 관계정보가 존재하는 모든 물리 저장소의
합에 걸린다. 그러므로 작은 고정 프로그램으로 raw GLIM 사건을 문맥 장부에 그대로 기록하면
학습 파라미터 `Theta`는 작아도 정확한 binding이 가능하다.

## 비용을 세 갈래로 분리

```text
Theta : corpus가 바뀌어도 고정되는 학습 rule/weight의 bytes
D     : 학습 corpus에서 영구 보존되는 datastore/table의 bytes
W(T)  : 한 실행 문맥 길이 T에서 생기고 종료 때 사라지는 working-memory bytes

deployment peak = |Theta| + |D| + max_T |W(T)|
```

- `D`를 숨기고 `Theta`만 세면 비모수 장부를 0-parameter model이라 부르는 명칭 착시다.
- `D=0`이고 `W(T)`만 자라면 작은 모델 + 큰 임시기억이라는 정직한 구조다.
- Transformer도 고정 weight와 context-growing KV cache를 함께 쓰므로 비교축 자체는 타당하다.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 고유 일반 예측기관 하나가 여섯 메커니즘, 비동형 불변량,
  matched TRUE/SHUFFLE/TOKEN을 통과해 READY_FOR_APPROVAL에 도달할 때까지 이론탐색.

GOAL의 현재 미해결 병목:
  raw GLIM occurrence 장부에서 next-loss만으로 자연 address/query를 만드는 법칙.

후보가 병목을 바꾸는 직접 메커니즘:
  관계별 occurrence를 합쳐 지우지 않고 W(T)에 분리 보존해 fixed-state 충돌을 제거.

GOAL 진전을 판정할 직접 측정값:
  natural nonlocal proof mass, BPC 증분, TRUE/SHUFFLE/TOKEN,
  |Theta|, |D|, W(T), peak bytes, latency, energy를 각각 측정.

성공 시 GOAL에서 달라지는 것:
  무벡터 exact binding과 획기적 parameter 절감이 동시에 가능해짐.

범위 이탈 방지:
  응용과제가 아니라 raw GLIM next-choice 일반예측만 다룸.
```

## GLIM이 실제로 줄일 수 있는 것

### 확인됨

1. prefix-free legal grammar와 forced transition은 illegal output과 불필요한 선택연산을 없앤다.
2. LCC는 예측확률을 바꾸지 않고 GLIM4-01 장부를 `737,155,368 -> 309,835,699 bytes`,
   약 `2.38x` 줄였다.
3. bit branch 출력은 거대 vocabulary row 없이 legal character probability를 구성할 수 있다.

### 아직 확인되지 않음

1. closed vocabulary의 full GLIM 주소는 token ID와 동형이라 관계 엔트로피 자체를 줄이지 않는다.
2. branch 출력의 parameter 절감이 lexical joint-distribution 손실을 이기는지는 CEPS에서 실패했다.
3. 100M LCC는 `504MB`이고 T64 checkpoint 약 `41.9MB`보다 여전히 약 `12x` 크다.

즉 GLIM으로 파라미터를 획기적으로 줄일 **가능성**은 있지만 현재 구현으로 달성됐다는 말은 틀리다.

## 이미 시험된 가장 가까운 형태

CBPD는 정확히 다음 구조였다.

```text
Theta = 작은 Boolean/MDL rule bank
D     = 0 corpus-growing row
W(T)  = raw GLIM leaf + ordered proof edge의 O(T) 이상 DAG
```

형식 gate에서는 encode/decode, binding, Compose, provenance, legal mass가 전부 통과했다. 그러나
자연 1M에서 Predict template `0/2,048`, proof gain `0`, nonlocal proof mass `0%`였다.

따라서 실패 원인은 장부 성장이나 파라미터 수가 아니다. **자연 raw bit만으로 의미관계의
address와 query가 태어나지 않은 것**이다. CBPD의 mask, distance, MDL 문턱을 조절하는 것은
봉인된 반복이다.

## 여섯 메커니즘 현재 상태

| 항목 | sequence-local GLIM 장부가 제공하는 것 | 남은 공백 |
|---|---|---|
| State | raw literal occurrence와 관계 edge를 W(T)에 보존 | 어떤 edge가 예측관계인지 |
| Write | occurrence ID별 address/value 분리 | self-born address law |
| Compose | DAG disjoint union + cross-boundary closure 가능 | 자연 shared rule 없음 |
| Read | exact query가 있으면 선택 조회 가능 | query 생성 법칙 없음 |
| Credit | proof/edge 사용량에 next-loss credit 가능 | 양의 자연 rule이 태어나지 않음 |
| LegalOutput | GLIM-C choice grammar로 exact 보장 | 통과 |

네 항목의 저장·형식은 해결됐고 `address/query birth` 하나가 핵심 공백이다.

## 다음 가설의 비동형 관문

장부를 다시 만드는 것만으로는 후보가 아니다. 다음 제안은 동시에 다음을 내야 한다.

1. `D=0` 또는 엄격히 bounded이며 `W(T)`는 문맥 종료 때 완전히 삭제된다.
2. address/query가 full token equality, suffix match, fixed GLIM phase, 외부 parser 없이 태어난다.
3. raw GLIM leaf가 output까지 counterfactual provenance를 가진다.
4. CBPD Boolean template보다 다른 상태 불변량과 자연 적용질량 `>=5%` 하한이 있다.
5. nonlocal incremental TRUE가 SHUFFLE/TOKEN보다 각각 `>=0.03 BPC`일 사전근거가 있다.
6. parameter 수뿐 아니라 `|Theta|+|D|+peak W(T)`와 실제 lookup 비용을 보고한다.

## 판정

사용자 지적대로 **큰 임시 장부를 허용해 파라미터를 크게 줄이는 방향은 공학적으로 말이 된다.**
63차의 장부 자동탈락 문구를 수정했다. 다만 CBPD가 이미 형식은 통과하고 자연 address/query
birth에서 실패했으므로, 현재 즉시 실행할 후보는 아니다.

다음 탐색은 새 장부 형식이 아니라 `small Theta`가 자연 관계주소와 query를 자가생성하는
비동형 법칙에만 집중한다.

## 내부 근거

- `GLIM4_P_CBPD_PRE_EXPERIMENT_REDUCTION_2026-08-29.md`
- `GLIM4_P_CBPD_1_10_50_VERDICT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE58_LEFT_INVERSE_BINDING_INFORMATION_BOUND_2026-08-29.md`
- `GLIM4_LCC_FINAL_ALGORITHM_SPEC_2026-08-26.md`
- `GLIM4_EFFICIENCY_GOAL_COMPLETION_AUDIT_2026-08-26.md`
