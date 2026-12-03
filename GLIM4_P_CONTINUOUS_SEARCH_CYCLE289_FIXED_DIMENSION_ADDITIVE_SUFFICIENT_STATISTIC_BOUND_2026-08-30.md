# GLIM4-P 연속탐색 Cycle 289 — 고정차원 additive sufficient statistic 경계

작성일: 2026-08-30  
상태: `NEW_PARAMETRIC_SUFFICIENCY_CONDITIONAL_POSITIVE__ORDER_POINT_READ_AND_PRECISION_GROWTH_BLOCK_GLIM_P__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL 관문

Cycle288에서 repeated known-key observations는 count로 접을 수 있었다. 이번에는 raw GLIM choice history의 모든 필요한
예측정보를 sample size와 무관한 차원의 statistic으로 접고 segment끼리 합성할 수 있는 정확한 조건을 감사한다.

핵심 구분은 다음이다.

```text
parameter sufficiency: unknown model parameter에 관한 sample evidence를 보존
predictive sufficiency: 모든 future continuation의 조건부분포를 보존
point-query sufficiency: 과거 임의 위치의 address-value를 나중에 읽을 수 있음
```

첫 번째가 성립한다고 뒤의 둘이 자동으로 성립하지 않는다.

## 1. 문헌의 실제 양성

Koopman의 1936 결과와 Pitman-Koopman-Darmois 계열 정리는 regular iid dominated family, parameter-independent support 등
조건 아래 sample size가 커져도 차원이 고정된 sufficient statistic을 갖는 family가 exponential-family 꼴로 강하게
제한됨을 보인다.

```text
p_theta(x) = h(x) exp(eta(theta) dot t(x) - A(theta))
T(x_1,...,x_n) = sum_i t(x_i)
```

따라서 iid/exchangeable exponential family에서는 additive statistic으로 likelihood와 parameter posterior를 exact하게
갱신할 수 있다. 이는 실제 양성이다.

단, 고전 정리를 raw discrete GLIM bit에 조건 없이 그대로 적용하면 안 된다. discrete sample-space 확장에는 별도 regularity
조건이 필요하다. GLIM에 직접 안전한 양성은 Bernoulli/categorical count처럼 이미 exponential-family인 경우다.

## 2. 순서 반례

pure additive Compose는 교환적이다.

```text
T(x ++ y) = T(x) + T(y) = T(y) + T(x) = T(y ++ x)
```

그러나 general sequence source는 `P(next|xy) != P(next|yx)`일 수 있다. 따라서 fixed-dimensional sum만으로는 ordered
language history를 exact하게 보존하지 못한다. 순서를 살리려면 boundary state와 noncommutative transition law가 필요하다.

fixed order-M Markov source에서는 다음이 가능하다.

```text
State    = transition counts N(context,next) + last M symbols + initial boundary
Write    = current M-context row의 next count 증가
Compose  = count addition + A suffix/B prefix에서 생기는 cross-boundary transitions
Read     = current last-M row의 posterior predictive distribution
```

이것도 실제 양성이다. 하지만 table dimension은 `|A|^M(|A|-1)`로 order에 지수적으로 커지고, arbitrary long-range dependency를
포착하려면 M 또는 context inventory가 커진다. 이는 CTW/LCC/finite-state predictive family다.

## 3. 고정차원과 고정메모리는 다르다

real statistic 하나에 binary history를 base expansion으로 넣으면 형식상 dimension은 1이다. 하지만 exact recovery에 필요한
precision은 history 길이에 따라 선형으로 자란다. 따라서 공학적으로 세야 할 것은 coordinate 수가 아니라 total bits다.

```text
integer count: dimension fixed, magnitude bit-length O(log n)
exact real encoding of arbitrary n-bit history: precision Omega(n)
N independent point queries: at least 2^N distinguishable states, hence Omega(N) bits
```

무한정밀 실수 한 개를 fixed memory로 계산하는 것은 틀리다. bounded precision을 명시하지 않는 fixed-dimensional claim은
GLIM 장부 축소 증거가 아니다.

## 4. parameter statistic은 semantic memory가 아니다

transition counts는 unknown transition probabilities에 대한 evidence를 보존한다. 그러나 sample에서 i번째 bit가 무엇이었는지,
어느 occurrence가 어느 entity와 연결됐는지, 나중의 query가 어느 row를 읽어야 하는지는 보존하지 않는다.

```text
같은 transition counts + 같은 boundary를 가진 서로 다른 histories
  -> Markov parameter likelihood는 같을 수 있음
  -> arbitrary past point Read의 answer는 다를 수 있음
```

즉 sufficient statistic은 assumed source family 안에서 불필요하다고 선언된 variation을 지운다. general language가 실제로 그
family인지 증명하지 않고 count를 쓰면 memory compression이 아니라 model restriction이다.

## 5. GLIM과의 실제 교집합

GLIM-C는 character의 legal choice/forced transition과 orthographic control state를 준다. 따라서 forced path를 제외하고
canonical choice event의 Bernoulli/Markov count를 만들 수 있다. 이것은 LCC가 이미 구현한 양성이다.

```text
GLIM 고유로 확인된 부분:
  legal choice event, forced path 제거, exact LegalOutput

generic 부분:
  exponential-family count, Markov transition table, conjugate update

없는 부분:
  natural language semantic process가 작은 GLIM-specific exponential family라는 법칙
  dynamic occurrence의 address-value binding과 selective point Read
  TOKEN/SHUFFLE보다 작은 minimal sufficient state를 보장하는 TRUE invariant
```

GLIM의 240 legal states와 59 choices가 orthographic source state를 작게 만들 뿐 semantic process의 Markov order나 sufficient
dimension을 작게 만든다는 증거는 없다. token ID를 fixed binary code로 바꿔도 같은 generic count를 만들 수 있다.

## 6. State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  GLIM-C legal state + fixed-family statistic tau + boundary context + parameter posterior.

Write(address,value):
  known iid/Markov feature t(event,context)를 tau에 더함.
  open-world semantic address의 생성은 정의되지 않음.

Compose(S_A,S_B):
  iid는 tau_A + tau_B.
  order-M Markov는 counts 합 + prefix/suffix cross-boundary 보정.

Read(query,state):
  assumed family의 next distribution은 읽을 수 있음.
  arbitrary past relation/occurrence point query는 읽을 수 없음.

Credit:
  likelihood/conjugate posterior update는 exact.
  latent semantic binder의 credit은 없음.

LegalOutput:
  GLIM-C가 legal branch distribution으로 normalize.
```

## 7. 근본·형식·공학 카드

```text
검증된 성공 원리:
  source family가 작은 exponential/finite-Markov statistic으로 실제 닫히면 history log를 합성 가능한 count로 접을 수 있다.

사용하는 GLIM 근본 구조:
  canonical choice event와 legal execution state.

형식 경계:
  commutative sum은 permutation-invariant.
  ordered Compose에는 boundary와 transition structure가 필요.
  parameter sufficiency는 point-query sufficiency가 아님.

공학 경계:
  statistic 차원과 precision/count bit-length를 함께 센다.
  Markov context table, prefix/suffix, posterior parameter, index를 total state에 포함한다.

미확인:
  raw GLIM proper-part가 controls에는 없는 작은 bounded-bit semantic sufficient statistic을 자생시킨다.
```

## 8. 과거 실패 환원

```text
iid/exchangeable additive count     -> order loss / Cycle280·288
fixed-order context counts          -> CTW/LCC/flow learner / Cycle241
learned finite predictive quotient  -> HMM/WFA/PSR/causal state / Cycle114·174
continuous sufficient hidden state  -> generic RNN/SSM vector state
exact single-real history encoding  -> growing precision ledger / INDEX
semantic key별 statistic            -> supplied binder + growing key map
```

## 9. 판정

```text
맞음:
  regular iid exponential families는 fixed-dimensional additive sufficient statistics를 갖는다.
  known fixed-order Markov source는 transition counts와 boundary context로 exact online prediction/Compose가 가능하다.

틀림:
  fixed dimension이면 fixed memory다.
  parameter sufficient statistic이 history order와 arbitrary point Read도 보존한다.
  GLIM legal compiler state만으로 natural language semantics가 small exponential/Markov family가 된다.

미확인:
  TRUE GLIM proper-part가 TOKEN/SHUFFLE보다 작은 bounded-bit predictive sufficient statistic을 만든다.
```

최종 판정은

`NEW_FIXED_DIMENSION_SUFFICIENT_STATISTIC_BOUND__UNDER_REGULAR_IID_PARAMETER_INDEPENDENT_SUPPORT_CONDITIONS_SAMPLE_SIZE_INDEPENDENT_FINITE_DIMENSIONAL_SUFFICIENCY_IS_STRONGLY_RESTRICTED_TO_EXPONENTIAL_FAMILIES_AND_ADMITS_ADDITIVE_NATURAL_STATISTICS__KNOWN_FIXED_ORDER_MARKOV_SOURCES_ADMIT_TRANSITION_COUNTS_PLUS_BOUNDARY_CONTEXT_AS_AN_EXACT_PARAMETRIC_PREDICTION_STATE__THESE_ARE_REAL_CONDITIONAL_POSITIVES__BUT_COMMUTATIVE_ADDITION_IS_PERMUTATION_INVARIANT_AND_CANNOT_DISTINGUISH_ORDERED_HISTORIES_WITH_DIFFERENT_FUTURES__MARKOV_SEGMENT_COMPOSE_REQUIRES_PREFIX_SUFFIX_BOUNDARIES_AND_CONTEXT_TABLES_GROWING_EXPONENTIALLY_WITH_ORDER__PARAMETER_SUFFICIENCY_DOES_NOT_PRESERVE_ARBITRARY_PAST_POINT_QUERIES_OR_DYNAMIC_ADDRESS_VALUE_BINDINGS__FIXED_REAL_DIMENSION_IS_NOT_FIXED_MEMORY_BECAUSE_EXACT_PRECISION_CAN_GROW_WITH_HISTORY_AND_INDEX_REQUIRES_OMEGA_N_BITS__GLIM_C_SUPPLIES_FINITE_ORTHOGRAPHIC_CONTROL_NOT_A_FINITE_DIMENSIONAL_SEMANTIC_EXPONENTIAL_FAMILY__THE_ROUTE_REDUCES_TO_LCC_CTW_MARKOV_COUNTS_OR_FINITE_PREDICTIVE_STATE_FAMILIES__NO_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

이다. 코드·학습·CPU/GPU는 실행하지 않는다.

## 10. 다음 비동형 관문

fixed dimension이라는 표현만으로 infinite-precision ledger를 숨기지 못하게 한다. 다음에는 **bounded-bit finite-precision
mergeable summary**가 approximate language prediction과 selective point Read 사이에서 얻을 수 있는 정확한 memory-error
tradeoff를 감사한다.

```text
통과조건:
  noncommutative order를 보존한다.
  total bits가 corpus length보다 sublinear임을 명시한다.
  arbitrary point Read 대신 허용하는 query/error class를 명시한다.
  Count-Min/CountSketch/Bloom filter처럼 supplied key를 전제하면 새 semantic binder로 계산하지 않는다.
  GLIM TRUE가 TOKEN/SHUFFLE보다 더 작은 summary를 갖는 source law가 있어야 한다.
```

이미 봉인된 generic sketch 구현을 재실험하지 않고, 존재조건과 lower bound만 감사한다.

## 1차 출처

- B. O. Koopman, *On Distributions Admitting a Sufficient Statistic* (1936), AMS:
  https://www.ams.org/journals/tran/1936-039-03/S0002-9947-1936-1501854-3/S0002-9947-1936-1501854-3.pdf
- Erling B. Andersen, *Sufficiency and Exponential Families for Discrete Sample Spaces* (1970):
  https://doi.org/10.1080/01621459.1970.10481160
- Garcia & Gonzalez-Lopez, *Minimal Markov Models*:
  https://arxiv.org/abs/1002.0729

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_01_최종판정.md`
- `GLIM4_LCC_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE114_DISCRETE_CAUSAL_STATE_SELF_GROUNDING_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE174_EXACT_ONLINE_ERASURE_EQUIVALENCE_AND_APPROXIMATE_RETENTION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE241_FLOW_CONSERVATION_LEARNER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE280_RELATIONAL_EXCHANGEABILITY_ENDPOINT_INCIDENCE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE281_SESSION_WIDTH_LAST_OCCURRENCE_INDEX_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE288_IDEMPOTENT_CRDT_MONOTONE_MEMORY_BOUND_2026-08-30.md`
