# GLIM4-P 연속탐색 Cycle 272 — universal prediction의 기억 성장·entropy 불변 경계

작성일: 2026-08-30  
상태: `NEW_UNIVERSAL_PREDICTION_MEMORY_GROWTH_AND_ENTROPY_INVARIANCE_BOUND__NO_READY_CANDIDATE`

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
  prior-free calibration은 next-symbol log loss를 보장하지 않고 predictive content를 kernel/test에 맡긴다.

후보가 병목을 바꾸는 직접 메커니즘:
  source class·prior를 지정하지 않고 stationary ergodic source의 평균 log loss를 entropy rate까지 내리는
  URCP(Universal Recurrence/Context Predictor)의 discrete count/dictionary Read.

직접 측정값:
  legal next-bit BPC, character BPC, finite-sample redundancy, active context/order 수,
  total count/index/boundary bytes, exact Compose, TRUE/SHUFFLE/TOKEN ownership, latency.

성공 시 달라지는 것:
  vector 없이 작은 고정 공식과 성장하는 이산 기억만으로 broad source universality를 얻는다.

범위 우회 방지:
  asymptotic theorem을 1M/10M/50M 승리로 바꾸지 않고, parameter와 total model state를 분리해 센다.
```

## 1. 문헌에서 성립하는 정확한 양성

stationary ergodic finite-alphabet source에는 source distribution을 미리 알지 않아도 normalized cumulative
log loss가 entropy rate에 수렴하는 universal code/probability assignment가 존재한다. Algoet은 infinite past에
조건화한 다음 outcome distribution의 universal prediction을 다뤘고, Ryabko는 universal coding과 prediction을
연결했다.

Ryabko식 한 구성은 각 Markov order `m`의 Krichevsky-Trofimov(KT) count predictor를 혼합한다.

```text
K_0(a | x_1...x_t) = (N_t(a)+1/2) / (t+|A|/2)
R(x_1...x_t) = sum_(m>=0) omega_(m+1) K_m(x_1...x_t)
```

이는 dense embedding 없이 literal context count와 order mixture만으로 정의된다. 따라서 **vector-free universal
average-log-loss predictor가 존재한다**는 명제는 맞다. 다만 보장은 누적평균/점근 보장이지 모든 시점의
conditional probability 일치, finite 1M 승리, Transformer보다 좋은 scaling을 뜻하지 않는다.

CTW는 bounded-memory tree source들을 효율적으로 혼합하고, Lempel-Ziv는 growing phrase dictionary로 stationary
ergodic coding universality를 얻는다. 셋 모두 예측 구조를 없앤 것이 아니라 context tree/count/dictionary에 넣는다.

## 2. 새 하한 — fixed context는 universal일 수 없다

임의의 고정 context depth `k`를 잡고 binary de Bruijn cycle of order `k+1`을 무한 반복하자. 초기 phase를 cycle
위에서 균등하게 고르면 shift가 한 orbit을 순환하는 stationary ergodic process이고 entropy rate는 0이다.

각 `k`-bit suffix `u` 뒤에는 cycle 한 주기 안에서 `0`도 한 번, `1`도 한 번 온다. 길이 `k+1` word `u0`, `u1`이
각각 정확히 한 번 존재하기 때문이다.

```text
Read가 last k bits에만 의존:
  P(next=0 | u) = P(next=1 | u) = 1/2
  loss = 1 bit/symbol

phase 또는 k+1 bits를 보존:
  next bit가 deterministic
  loss = 0 bit/symbol
```

따라서 모든 stationary ergodic finite-alphabet source에 universal인 predictor는 fixed context depth로 닫히지 않는다.
context depth가 자라거나 그 source의 phase와 동등한 richer state가 자라야 한다. finite-precision `B`-bit engineering
state도 최대 `2^B`개의 구별 가능한 상태뿐이므로 predictive phase가 더 많은 source 전체를 fixed B로 덮지 못한다.
이 주장은 무한정밀 실수 하나에 무한정보를 숨기는 비공학적 모델에는 적용하지 않는다.

## 3. 새 불변식 — 가역 GLIM 치환은 predictive information을 늘리지 않는다

`phi`가 prefix-free injective character-to-GLIM code라 하자. concatenated code `phi(X_1^n)`는 unique decoding되므로
character block과 encoded bitstring 사이가 일대일이다. 따라서 모든 finite block에서 정확히

```text
H(phi(X_1^n)) = H(X_1^n)
-log P_phi(phi(x_1^n)) = -log P_X(x_1^n)
```

이다. per-bit rate는 code length 때문에 재척도화될 수 있지만 per-character ideal predictive information은 늘지
않는다. TRUE, SHUFFLE, TOKEN이 모두 injective이고 codeword multiset/length까지 matched라면 universal asymptotic
theorem은 어느 arm에도 GLIM ownership을 주지 않는다.

TRUE가 이길 수 있는 유일한 자리는 finite-sample inductive bias와 계산이다. canonical proper part가 실제 future law를
공유하게 해 count를 더 빨리 모으거나, 같은 loss에서 law+route/index+exception의 total bits를 줄여야 한다.

## 4. 작은 parameter 공식과 큰 model state는 양립한다

KT smoothing과 order weight 공식 자체는 작고 고정되어 있다. 이 의미에서는 `parameter 수가 매우 작다`가 맞다.
그러나 학습된 checkpoint 정보는 active orders의 `N(context,next)` counts, context/dictionary nodes, mixture evidence,
boundary와 legal state에 있다. source 범위를 넓힐수록 이 state가 자란다.

```text
algorithmic parameters:  작은 고정 식, smoothing constant, order prior
learned model state:      context counts/tree/dictionary/index, order evidence, boundaries
total model bytes:        둘을 모두 합산
```

따라서 `장부는 커도 parameter는 작게`는 가능하지만, total model size와 inference memory까지 획기적으로 작다는 뜻은
아니다. 기존 GLIM4-01은 direct-bit 구조를 지켰지만 약 737 MB ledger와 T64 열세가 남았고, GACTM-CTW는 1M에서
arm당 7,733,189 nodes를 썼다. state를 parameter 이름 밖으로 빼도 공학 비용은 사라지지 않는다.

## 5. Compose의 정확한 양성과 경계

fixed order `k`에서는 충분통계가 명확하다.

```text
State_k(segment):
  all N(u,a), |u|<=k
  first k bits
  last k bits
  length

Compose(A,B):
  내부 counts를 더하고 A suffix와 B prefix 사이 cross-boundary windows를 추가
```

이 Compose는 exact하고 associative하다. 이는 실제 양성이다.

하지만 all-order universal mixture에서는 observed length와 함께 active maximum order와 observed context 수가 자란다.
exact Compose는 모든 active order의 counts/evidence와 그 최대 order까지의 boundaries를 보존해야 한다. LZ도 phrase
dictionary와 parsing boundary가 자란다. 요약을 fixed size로 자르면 더 긴 de Bruijn/recurrence source를 놓치고,
보존하면 exact recurrence ledger다. universality가 growing ledger를 없애지 않는다.

## 6. URCP 여섯 메커니즘 감사

### State

GLIM-C legal execution state, 각 active order의 literal context counts, order posterior/evidence, first/last boundaries 또는
LZ/CTW dictionary. broad universality에서는 growing state다.

### Write(address, value)

`address=literal suffix/context`, `value=next GLIM bit`로 exact count를 올린다. recurrence는 배우지만 semantic relation을
추상화한 address가 아니라 literal history address다.

### Compose(S_A, S_B)

fixed `k`에서는 count union+cross-boundary update로 exact다. unbounded-order exact universality에서는 growing counts와
growing boundary를 유지해야 하므로 bounded predictive state가 아니다.

### Read(query, state)

`Q(a|history)=R(history+a)/R(history)`로 order-mixture next-bit probability를 낸다. forced edge와 GLIM-C legal mask를
적용하면 character joint probability로 정확히 정규화할 수 있다.

### Credit

next-symbol log loss가 observed context count와 order evidence를 갱신한다. literal contexts에는 credit가 도달하지만,
동적 semantic relation address를 발견·재생하는 credit law는 없다.

### LegalOutput

binary choice-state probability와 forced transition을 prefix-free GLIM grammar로 실행하면 legal mass 1이다. 이는
compiler 양성이며 recurrence engine 고유성은 아니다.

### 판정

URCP는 vector 없는 general average-log-loss theorem과 exact fixed-order Compose를 제공한다. 그러나 universal 범위의
대가는 growing literal memory이고, GLIM 고유 semantic Gather/Write/query를 만들지 않는다.

## 7. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  관측 증거를 exact count/dictionary로 보존하고 여러 context 시간척도를 mixture한다.

검증된 성공원리 B:
  literal recurrence address로 필요한 증거만 선택 읽고 legal branch에 직접 정규화한다.

사용하는 GLIM 근본 구조:
  문자-비트 직접 치환, prefix-free choice execution, forced path 제거는 인과적으로 쓴다.
  C/J/T proper-part가 recurrence의 semantic state를 자동 공급하지는 않는다.

형식 계약:
  finite-alphabet stationary ergodic source의 normalized log loss -> entropy rate,
  prefix-free legal mass 1, fixed-k exact associative Compose, total state accounting.

공학 경로:
  dense vector multiply는 없지만 irregular hash/tree lookup과 state growth가 있다.
  GPU locality는 약하고 CPU cache·index 비용, checkpoint bytes, query latency를 함께 재야 한다.

generic 부분:
  KT, universal coding, Markov-order mixture, CTW, LZ dictionary.

GLIM 고유분:
  canonical proper-part sharing이 matched controls보다 finite-sample redundancy와 total stored bits를 줄이는 부분만 인정.

미확인:
  lexical residual을 잃지 않으면서 그 sharing law가 natural corpus에서 nonlocal prediction까지 확장되는가.
```

## 8. matched TRUE/SHUFFLE/TOKEN과 기존 실험

세 arm에 같은 universal-code family, order schedule, count budget, smoothing, legal executor, codeword multiset, total stored
bits를 준다. asymptotic universality는 세 invertible encodings에 공통이므로 GLIM ownership 기준은 finite 구간에서

```text
TRUE - max(SHUFFLE,TOKEN) >= 0.03 BPC
nonlocal affected probability mass >= 5%
total law+route/index+exception bits 감소
absolute token/character baseline 품질 통과
```

다.

GACTM-CTW의 1M 결과에서 TRUE는 SHUFFLE보다 `0.183819 BPC`, TOKEN보다 `0.127674 BPC` 좋았다. 이는 real control
signal이다. 하지만 TOKEN_BIGRAM보다 `0.681623 BPC` 나빴고, grammar right-language quotient가 lexical identity를
버린 원인이 확정됐다. depth/prior/state-count 튜닝은 sealed다. universal all-order context를 더하면 lost identity를
literal trie/count ledger로 되가져오는 것이므로 새 GLIM general predictor가 아니라 기존 context-table 계보다.

## 9. 과거 계보 환원

```text
Cycle157 universal prediction escape:
  bounded source class/oracle에 의존한 경로였다. 이번 stationary-ergodic theorem은 더 넓은 실제 양성이다.

Cycle99 / GLIM4-01 context ledgers:
  literal history를 키로 보존하는 구현 계보. URCP의 finite engineering state가 이 계보로 환원된다.

GACTM-CTW:
  GLIM grammar state+CTW의 직접 선행 실험. control signal은 있었지만 absolute prediction이 실패했다.

Cycle214 ledger necessity:
  ledger growth 자체가 자동 탈락은 아니다. 탈락 원인은 GLIM-owned Gather law와 total cost 감소가 없다는 것이다.

Cycle271 defensive forecasting:
  calibration이 아니라 normalized log loss universality를 주므로 이론 보장은 비동형이다.
  대신 predictive information을 growing recurrence state에서 얻는다.
```

## 10. 최종 판정

`NEW_UNIVERSAL_PREDICTION_MEMORY_GROWTH_AND_ENTROPY_INVARIANCE_BOUND__STATIONARY_ERGODIC_FINITE_ALPHABET_SOURCES_ADMIT_VECTOR_FREE_UNIVERSAL_PROBABILITY_ASSIGNMENTS_WITH_AVERAGE_LOG_LOSS_CONVERGING_TO_ENTROPY_RATE__A_REPEATED_DE_BRUIJN_CYCLE_OF_ORDER_K_PLUS_ONE_HAS_ZERO_ENTROPY_RATE_BUT_FORCES_ANY_K_CONTEXT_PREDICTOR_TO_ONE_BIT_PER_SYMBOL__UNIVERSALITY_THEREFORE_REQUIRES_GROWING_CONTEXT_DEPTH_OR_EQUIVALENT_SOURCE_STATE__PREFIX_FREE_INJECTIVE_GLIM_RECODING_PRESERVES_FINITE_BLOCK_ENTROPY_AND_IDEAL_LOG_PROBABILITY_EXACTLY__THE_RYABKO_KT_MIXTURE_HAS_A_SMALL_FIXED_FORMULA_BUT_GROWING_CONTEXT_COUNT_STATE__EXACT_ALL_ORDER_COMPOSE_RETAINS_THE_SAME_GROWING_LEDGER__EXISTING_GACTM_CTW_HAS_REAL_TRUE_CONTROL_SIGNAL_BUT_FAILS_ABSOLUTE_QUALITY_AND_IS_SEALED__NO_GLIM_OWNED_SEMANTIC_WRITE_GATHER_OR_QUERY__NO_READY_CANDIDATE`

따라서 URCP 코딩·학습·CPU/GPU 실험은 실행하지 않는다.

## 11. 다음 비동형 frontier

다음에는 asymptotic entropy rate가 아니라 **finite-sample minimax redundancy**를 감사한다. canonical GLIM proper-part
parameter tying이 lexical residual을 보존하면서 matched TOKEN/SHUFFLE보다 source-class dimension 또는 description
length를 줄이는 structured universal code가 존재하는지가 관문이다.

성공 조건은 GLIM 구조에서 직접 유도된 sharing law, unseen natural relation에 대한 extension rule, 그리고 같은 absolute
loss에서 더 작은 `law+route/index+exception` total bits다. 이것이 성립하지 않으면 grammar quotient, OOV morphology
sidecar, generic context ledger 중 하나로 닫는다. 더 긴 context order 튜닝은 반복하지 않는다.

## 12. 1차 문헌

- Paul H. Algoet, “Universal Schemes for Prediction, Gambling and Portfolio Selection,” Annals of Probability 20, 1992. https://doi.org/10.1214/aop/1176989811
- Boris Ryabko, “Prediction of Random Sequences and Universal Coding,” Problems of Information Transmission 24(2), 1988. https://www.boris.ryabko.net/prinftran88f.pdf
- Frans M. J. Willems, Yuri M. Shtarkov, Tjalling J. Tjalkens, “The Context-Tree Weighting Method: Basic Properties,” IEEE Transactions on Information Theory 41(3), 1995. https://www.itsoc.org/publications/papers/the-context-tree-weighting-method-basic-properties
- Jacob Ziv, Abraham Lempel, “A Universal Algorithm for Sequential Data Compression,” IEEE Transactions on Information Theory 23(3), 1977. https://doi.org/10.1109/TIT.1977.1055714

