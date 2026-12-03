# GLIM4-P 연속탐색 Cycle 271 — defensive forecasting의 calibration·log-loss·Compose 경계

작성일: 2026-08-30  
상태: `NEW_DEFENSIVE_FORECASTING_LOGLOSS_AND_COMPOSE_BOUND__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 잃지 않은 채,
  말뭉치의 동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 general predictor를 찾는다.

현재 미해결 병목:
  possible-world set과 prior-free minimax만으로는 nonuniform next-choice probability가 생기지 않는다.

후보가 병목을 바꾸는 직접 메커니즘:
  stochastic prior 없이 sequential game의 Skeptic test를 매 step 무력화하는
  GDF(GLIM Defensive Forecaster) probability Read.

직접 측정값:
  legal next-bit NLL/BPC, feature-conditional calibration, resolution, nonlocal affected mass,
  State 성장률, Compose exactness, TRUE/SHUFFLE/TOKEN ownership, 실제 latency/memory.

성공 시 달라지는 것:
  world prior 없이도 raw GLIM 흐름에서 학습된 point probability와 관계별 calibration을 얻는다.

범위 우회 방지:
  calibration 응용이 아니라 general next-choice NLL과 관계 State의 여섯 메커니즘을 감사한다.
```

## 1. 문헌에서 성립하는 정확한 양성

Vovk, Takemura, Shafer의 binary protocol은 매 round side information `x_n`, forecast `p_n`, outcome `y_n` 순서로
진행된다. Skeptic의 stake가 forecast에 연속이면 Forecaster는 그 capital이 늘지 않는 `p_n`을 고를 수 있다.
K29의 kernel form은 과거 residual을

`S_n(p) = sum_(i<n) K((p,x_n),(p_i,x_i))(y_i-p_i)`

로 합하고, root가 있으면 `S_n(p_n)=0`, 없으면 sign에 따라 endpoint `0` 또는 `1`을 낸다. RKHS feature map
`Phi`를 쓰면 선택된 feature/test class에 대해 대략 `O(sqrt(n))`인 누적 residual bound를 얻는다. linear-protocol
확장은 multi-class와 kernel-relative calibration/resolution도 다룬다.

그러므로 **prior 없이 point forecast를 순차 구성할 수 있다**는 좁은 명제는 맞다. 다만 논문의 보장은 임의의
의미를 발견하는 것이 아니라 미리 고른 continuous Skeptic strategy 또는 kernel feature class가 검출하는
불일치를 막는 것이다.

## 2. 새 반례 1 — calibration guarantee는 log-loss safety가 아니다

`K`가 모든 두 forecast에서 양수인 Gaussian 같은 kernel이고 같은 `x`가 반복된다고 하자. 첫 round에는
`S_1=0`이라 어떤 `p_1`도 root다.

```text
if p_1 < 1:
  Reality chooses y_1=1
  then S_2(p)>0 for every p, so K29 outputs p_2=1
  Reality chooses y_2=0
  log loss = -log(1-p_2) = infinity

if p_1 = 1:
  Reality chooses y_1=0
  then S_2(p)<0 for every p, so K29 outputs p_2=0
  Reality chooses y_2=1
  log loss = -log(p_2) = infinity
```

즉 K29의 defensive/calibration theorem은 두 단계 worst-case next-symbol NLL조차 제한하지 않는다. endpoint를
`epsilon`으로 clip하면 무한대는 피하지만 손실 `-log epsilon`과 calibration theorem 변경을 지불하며, semantic
branch ranking은 생기지 않는다. log-loss regret를 얻는 expert-advice 확장은 expert predictions와 그 집합을
필요로 하므로 예측정보는 experts가 소유한다.

## 3. 새 반례 2 — calibration은 probability를 식별하지 않는다

binary sequence가 `0,1,0,1,...`라고 하자.

```text
Forecaster A: every p_t=1/2
  global calibration error -> 0
  per-symbol log loss = log 2

Forecaster B: side information t mod 2를 써서 p_t=y_t in {0,1}
  each probability bucket is exactly calibrated
  per-symbol log loss = 0
```

둘 다 calibrated지만 predictive quality는 완전히 다르다. parity를 검사하는 side feature/test가 없으면 A를
기각할 수 없다. 따라서 probability의 해상도와 의미는 calibration 원리 자체가 아니라 `x`, kernel, test 또는
expert class에 들어 있다.

더 강한 모든 checking rule에 대해 deterministic calibration을 요구하면 Oakes식 adversary가 forecast의 반대편
outcome을 골라 깨뜨릴 수 있다. continuous defensive forecasting은 검사자를 연속 class로 제한하고, arbitrary
dependence를 다루는 판은 forecast randomization을 허용한다. 이것도 보장이 test protocol에 상대적임을 뜻한다.

## 4. State의 vector-or-ledger 경계

finite feature map이면 K29 state를

`R_n = sum_(i<=n) (y_i-p_i) Phi(p_i,x_i)`

라는 고정차원 residual vector로 줄일 수 있다. 이 경우 general meaning은 `Phi`가 정한 좌표에만 기록된다.
raw GLIM Boolean tests를 좌표로 쓰면 이름만 vector가 아닐 뿐 finite counter array다. test bank 밖의 관계는
구별되지 않는다.

universal/nonparametric kernel을 exact하게 쓰면 `S_n(p)` 계산에 과거 `(p_i,x_i,y_i-p_i)` support vectors를
남겨야 한다. dictionary approximation을 하지 않으면 State가 corpus와 함께 `O(n)`으로 자란다. approximation을
하면 어떤 relation residual을 버려도 되는지 별도 learned geometry가 필요하다.

따라서 GDF의 상태 선택은 다음 둘로 닫힌다.

```text
finite Phi:       generic fixed vector/counter state, fixed relation capacity
exact rich K:     growing kernel support ledger
```

GLIM bits를 kernel side information으로 넣는 것만으로 이 경계가 바뀌지 않는다.

## 5. prequential Compose 장애

actual online trajectory에서 finite-feature residual은 더할 수 있지만, segment `B`를 빈 상태에서 미리 요약한
`R(B)`는 prefix `A` 뒤에 그대로 붙일 수 없다. `B` 안의 forecast가 incoming state에 의존하기 때문이다.

`R(A++B) = R(A) + sum_(j in B)(y_j-p_j^(A->B)) Phi(p_j^(A->B),x_j)`

반면 standalone `R(B)`에는 일반적으로 다른 `p_j^(empty->B)`가 들어간다. 그러므로 `R(A)+R(B)`는 exact
Compose가 아니다. 한 round `1`을 tie `p=1/2`에서 각각 따로 요약하면 두 residual은 `1/2,1/2`지만, 연속
`1,1`에서는 둘째 forecast가 `1`이 되어 최종 residual은 `1/2`이지 합 `1`이 아니다.

exact segment Compose를 하려면 `B`를 모든 incoming states에 대한 transition operator `T_B`로 저장하거나,
raw `(x,y)`를 보존해 forecasts를 다시 재생해야 한다. 특수 finite statistic이 없는 general kernel에서는 전자는
piecewise/nonlinear operator로 커지고 후자는 sequence ledger다. GDF에는 bounded exact `Compose(S_A,S_B)`가 없다.

## 6. GDF 여섯 메커니즘 감사

### State

GLIM-C program state와 finite residual vector/counter bank, 또는 past support-vector ledger. 전자는 fixed test
capacity이고 후자는 corpus-linear state다.

### Write(address, value)

`address=Phi(p,x)`, `value=y-p`로 residual을 쓴다. address를 만드는 kernel/test가 supplied면 semantic Write가
아니고, 학습하면 feature/expert discovery가 원래 병목으로 돌아온다.

### Compose(S_A, S_B)

online continuation은 가능하지만 independently summarized segment의 exact binary Compose는 위 prequential
feedback 때문에 성립하지 않는다. transition operator 또는 replay ledger가 필요하다.

### Read(query, state)

`S_n(p)=0` root나 endpoint를 찾아 next legal bit probability를 낸다. 이는 chosen tests에 대한 hedge price이며
general next-symbol conditional probability나 NLL optimum이 아니다.

### Credit

관측 뒤 residual `(y-p)`가 같은 test feature를 갱신한다. 이미 있는 test의 calibration credit는 도달하지만,
새 semantic address/query를 태어나게 하는 credit는 없다. experts를 추가·weight하면 Cycle45 online expert state다.

### LegalOutput

각 GLIM choice-state의 binary `p`를 `[0,1]`에 두고 forced edge를 확률 1로 실행하면 prefix-free GLIM-C에서
합법 문자 공동분포와 mass 1을 정확히 만들 수 있다. 이 양성은 compiler 층이다.

### 판정

prior-free point Read와 test-relative calibration은 성립한다. 하지만 NLL safety, semantic feature birth,
compact exact Compose와 GLIM-owned relation learning은 동시에 닫히지 않는다.

## 7. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  관측 뒤 residual을 버리지 않고 현재 side information과 비슷한 과거에 조건화한다.

검증된 성공원리 B:
  현재 query와 과거 address의 match를 통해 필요한 증거만 읽는다.

사용하는 GLIM 근본 구조:
  choice event와 legal branch support는 직접 사용하며 forced path는 exact compiler로 제거한다.
  C/J/T proper-part가 general semantic kernel/test를 주지는 않는다.

형식 계약:
  p in [0,1], prefix-free legal mass 1, feature-relative residual bound,
  finite next-bit log loss, exact segment Compose.

공학 경로:
  finite d면 update/read 비용 O(d)이지만 vector state이고 relation capacity가 고정된다.
  exact kernel이면 support와 query 비용이 O(n); approximation 오차·latency·memory를 모두 합산해야 한다.

generic 부분:
  defensive forecasting, RKHS kernel, calibration, online expert regret.

GLIM 고유분:
  choice-event compiler와 canonical proper-part test가 controls보다 예측 residual을 줄이는 부분만 인정한다.

미확인:
  raw GLIM에서 큰 natural relation test class가 자생하고 held-out NLL을 개선하는가.
```

## 8. matched TRUE/SHUFFLE/TOKEN

세 arm에 같은 legal executor, test/kernel dimension, support budget, clipping, update 수와 output contract를 준다.
decoded text나 external feature가 `x`이면 세 arm이 같은 predictor를 얻으므로 GLIM ownership이 아니다.

GLIM-C의 59 choice states와 C/J/T/length tests만 쓰면 direct-bit 구조는 남지만 finite morphology calibration
sidecar다. general predictor 승격은 nonlocal affected mass `>=5%`, finite held-out NLL, 그리고
`TRUE-max(SHUFFLE,TOKEN) >= 0.03 BPC`를 동시에 만족해야 한다. defensive theorem은 이 셋을 예측하지 않는다.

## 9. 과거 계보 환원

```text
Cycle45 version-space:
  expert/test class를 enumerated hypotheses로 두고 loss로 weight하는 경로.

Cycle47 probabilistic circuit:
  rich joint dependencies를 exact factor state로 보존하는 경로.

Cycle99 context mixing / GLIM4-01 ledgers:
  exact context similarity와 residual을 growing table로 유지하는 경로.

Cycle270 credal minimax:
  static uncertainty set 대신 sequential tests로 probability를 고른다는 점은 비동형이지만,
  probability information이 test/kernel class에 있다는 경계는 같다.
```

GDF의 새 양성은 prior 없이 operational point price를 만드는 것이다. 새로 확인된 실패는 그 가격이 calibration에는
유효해도 next-symbol log loss에는 무한대일 수 있고, rich test resolution의 대가가 vector feature 또는 ledger라는 점이다.

## 10. 최종 판정

`NEW_DEFENSIVE_FORECASTING_LOGLOSS_AND_COMPOSE_BOUND__A_FORECASTER_CAN_CHOOSE_PRIOR_FREE_BINARY_PRICES_THAT_DEFEAT_ANY_FIXED_CONTINUOUS_SKEPTIC_TEST_AND_ACHIEVE_FEATURE_RELATIVE_CALIBRATION_RESOLUTION__THIS_DOES_NOT_IDENTIFY_OR_OPTIMIZE_THE_LANGUAGE_NEXT_SYMBOL_DISTRIBUTION__FOR_STRICTLY_POSITIVE_K29_KERNELS_AN_ADAPTIVE_TWO_ROUND_SEQUENCE_CAN_FORCE_AN_ENDPOINT_FORECAST_THEN_ZERO_PROBABILITY_ON_THE_OUTCOME_AND_INFINITE_LOG_LOSS__CALIBRATION_ALONE_IS_NONUNIQUE_AND_CAN_MISS_DETERMINISTIC_CONTEXT_STRUCTURE__PREDICTIVE_ASYMMETRY_LIVES_IN_THE_KERNEL_TEST_OR_EXPERT_CLASS__FINITE_FEATURES_ARE_A_GENERIC_VECTOR_STATE_AND_EXACT_RICH_KERNELS_ARE_A_GROWING_SUPPORT_LEDGER__PRECOMPUTED_SEGMENT_FORECASTS_DO_NOT_COMPOSE_BECAUSE_LATER_FORECASTS_DEPEND_ON_THE_INCOMING_STATE__NO_GLIM_OWNED_RELATION_WRITE_QUERY_OR_CREDIT__NO_READY_CANDIDATE`

따라서 GDF 코딩·학습·CPU/GPU 실험은 실행하지 않는다.

## 11. 다음 비동형 frontier

다음에는 finite source class, stochastic prior, vector state 없이도 stationary ergodic finite-alphabet source에서
평균 log loss가 entropy rate에 수렴하는 `universal recurrence/context coding predictor`를 감사한다. Cycle157의
bounded HMM·program oracle와 달리 source model을 고정하지 않는 양성이다. 관문은 이 universality가 unbounded
context/count dictionary를 필수로 하는지, 그리고 가역 GLIM bitstream이 matched TOKEN/SHUFFLE보다 recurrence
sample complexity나 Compose 비용을 실제로 줄이는지다.

## 12. 1차 문헌

- Vladimir Vovk, Akimichi Takemura, Glenn Shafer, “Defensive Forecasting,” AISTATS 2005. https://proceedings.mlr.press/r5/vovk05a.html
- Vladimir Vovk, Ilia Nouretdinov, Akimichi Takemura, Glenn Shafer, “Defensive Forecasting for Linear Protocols,” ALT 2005. https://arxiv.org/abs/cs/0506007
- Vladimir Vovk, “Defensive Forecasting for Optimal Prediction with Expert Advice,” 2007. https://arxiv.org/abs/0708.1503
- Vladimir Vovk, “Continuous and Randomized Defensive Forecasting: Unified View,” 2007. https://arxiv.org/abs/0708.2353
- David Oakes, “Self-Calibrating Priors Do Not Exist,” JASA 80(390), 1985. https://doi.org/10.1080/01621459.1985.10478117

