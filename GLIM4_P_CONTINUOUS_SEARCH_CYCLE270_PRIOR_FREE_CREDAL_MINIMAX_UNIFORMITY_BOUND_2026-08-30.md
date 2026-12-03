# GLIM4-P 연속탐색 Cycle 270 — prior-free credal minimax와 균등화 경계

작성일: 2026-08-30  
상태: `NEW_MINIMAX_UNIFORMITY_BOUND__NO_READY_CANDIDATE`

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
  possible-world 집합은 certain/possible만 정하고 non-certain next-choice probability를 식별하지 못한다.

후보가 병목을 바꾸는 직접 메커니즘:
  하나의 prior를 택하지 않고 credal set 전체에 대한 최악의 log loss를 최소화하는
  PCM(Prior-free Credal Minimax) Read.

직접 측정값:
  uncertainty-set 폭, robust log loss, natural nonlocal coverage, Compose 보존 오차,
  incremental BPC, TRUE/SHUFFLE/TOKEN ownership, constraint/factor/proof total bytes.

성공 시 달라지는 것:
  world별 학습 weight 없이도 합법 branch 위의 정규화된 prediction을 얻는다.

범위 우회 방지:
  불확실성 철학이 아니라 general next-choice의 State/Write/Compose/Read/Credit를 감사한다.
```

## 1. 문헌에서 성립하는 조건부 양성

credal set `K`는 하나의 분포가 아니라 허용되는 확률분포들의 집합이다. Cozman의 credal network는 이런 convex
sets of probability measures를 DAG와 결합해 independence, strong/natural extension과 inference를 정의한다.
Grunwald와 Dawid는 maximum entropy와 worst-case expected loss minimization이 zero-sum game에서 dual이며,
robust Bayes act는 **주어진 분포 family와 loss** 안에서 구해진다는 것을 보였다.

따라서 informative bounds, moments, factor constraints가 이미 들어 있는 `K`에 대해

`q* = argmin_q sup_(p in K) E_p[-log q(Y)]`

를 풀면 합법 branch 위의 정규화된 robust distribution을 얻을 수 있다. 이 조건부 양성은 맞다. 다만 정보는
optimizer가 아니라 `K`의 제약에 있다.

## 2. 새 정리 — full possible-set의 minimax Read는 균등분포다

합법이고 아직 배제되지 않은 next branch 집합을 `S`, `|S|=m`이라 하자. prior-free를 가장 강하게 해석해
`K=conv{delta_b : b in S}`로 두면 Nature는 임의의 branch에 확률 1을 둘 수 있다. 그러면

`sup_(p in K) E_p[-log q(Y)] = max_(b in S)(-log q_b) = -log min_(b in S) q_b`.

확률합이 1이므로 `min_b q_b <= 1/m`이다. 최악손실의 하한은 `log m`이고, 모든 branch에 `1/m`을 줄 때만
그 하한에 도달한다. 즉

`q*_b = 1/m` for every `b in S`.

이는 가능성만 아는 상태에서의 안전한 대칭 선택이지 corpus의 의미·문체·관계 확률 학습이 아니다. nonuniform
prediction을 만들려면 lower/upper probability, moment, source class, world weight, expert performance 같은
informative constraint를 `K`에 추가해야 한다. 그 순간 prior-free라는 핵심 주장은 사라진다.

## 3. credal marginal summary의 Compose 반례

두 segment가 각각 Boolean variable `X`, `Y`에 대해 정확한 marginal `P(1)=1/2`만 보존한다고 하자. 다음 두
joint credal states는 segment-local summaries가 같다.

```text
K_equal:     P(X=Y)=1
K_opposite:  P(X!=Y)=1
```

하지만 query `X=Y`의 lower/upper probability는 첫 state에서 `[1,1]`, 둘째에서 `[0,0]`이다. 따라서 marginal
interval만으로는 cross-segment Read를 복원할 수 없다.

exact Compose를 하려면 shared variables, joint correlation constraints, provenance 또는 possible-world factors를
남겨야 한다. 독립성 가정은 외부 law이고, 일반 joint를 보존하면 state가 조합적으로 커지거나 Cycle47의
probabilistic circuit/factor graph가 된다. credal interval은 장부를 없애지 않고 어떤 correlation을 버릴지만 정한다.

## 4. PCM 여섯 메커니즘 감사

### State

GLIM-C legal state, semantic worlds/variables, credal constraints `K`, 그리고 exact Compose에 필요한 joint
factor/provenance. branch support만 남기면 균등분포이고, informative `K`를 남기면 그 제약 장부가 핵심 state다.

### Write(address, value)

observation으로 `K`를 교차·축소하거나 factor constraint를 갱신한다. raw GLIM literal은 legal branch address를
주지만 semantic variable, relation, world constraint를 자동으로 주지 않는다.

### Compose(S_A, S_B)

shared variables와 joint constraints를 보존한 full factor state라면 intersection/pushforward로 가능하다. marginal
summary끼리는 위 correlation 반례 때문에 불가능하다. exactness를 요구하면 factor/proof ledger가 필요하다.

### Read(query, state)

robust minimax log-loss distribution은 계산 가능하다. 그러나 full possible simplex에서는 unique uniform이고,
informative `K`에서만 nonuniform하다. solver는 `K`에 없던 의미질량을 생성하지 않는다.

### Credit

새 관측은 inconsistent worlds를 제거할 수 있다. hypothesis의 상대 신뢰를 학습하려면 empirical loss/weight가
필요하며 Cycle45 version-space/weighted-majority 또는 CBPD/RAPI weighted proof로 환원된다.

### LegalOutput

GLIM-C illegal branch에 질량 0을 강제하고 legal support 위에서 합 1인 `q*`를 낼 수 있다. 이 계약은 닫히지만
semantic ranking의 출처는 닫히지 않는다.

### 판정

정규화된 robust Read 자체는 성립한다. prior-free full uncertainty에서는 균등분포로 끝나며, informative prediction에
필요한 raw Write, compact Compose, learnable Credit를 GLIM proper-part가 제공하지 못한다.

## 5. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  식별되지 않은 point probability를 거짓 정밀도로 만들지 않고 uncertainty set을 보존한다.

검증된 성공원리 B:
  legal support와 hard constraints는 결과를 바꾸지 않는 compiler-style 불변량이다.

사용하는 GLIM 근본 구조:
  raw GLIM legal branch를 probability support로 유지하고 C/J/T 조립을 hard mask에 쓴다.
  semantic world 변수와 확률 constraint는 GLIM grammar가 주지 않는다.

형식 계약:
  K nonempty, q_b>=0, sum q=1, illegal mass=0, worst-case log-loss minimax,
  shared-variable correlation을 보존하는 exact Compose.

공학 경로:
  작은 factorized K면 robust inference가 가능하다.
  일반 joint K, constraint intersection, fallback predictor의 시간·메모리·전력은 모두 합산한다.

generic 부분:
  credal set, robust Bayes, maximum entropy, minimax log loss, factor graph.

GLIM 고유분:
  canonical proper-part가 controls보다 더 짧고 정확한 semantic constraints를 raw corpus에서 Write하는 부분만 인정한다.

미확인:
  그런 GLIM-owned constraint birth와 natural nonlocal probability mass가 존재하는가.
```

## 6. matched TRUE/SHUFFLE/TOKEN

세 arm에 같은 semantic variables, credal constraints, legal executor, solver와 총 state/constraint budget을 준다.
`K`가 decoded text 뒤에서 공급되면 세 arm은 같은 robust distribution을 내므로 GLIM ownership이 아니다.

TRUE 소유권은 raw C/J/T proper-part가 external parser/schema 없이 future general corpus에서 informative `K`를 만들고,
`TRUE−max(SHUFFLE,TOKEN) >= 0.03 BPC`, nonlocal affected mass `>=5%`, 더 낮은 total factor/fallback cost를 동시에
보일 때만 인정한다. 현재 증거는 없다.

## 7. 과거 계보 환원

```text
Cycle45 version-space:
  deterministic hypotheses를 관측으로 제거하거나 loss로 weight하면 같은 expert-state 계열이다.

Cycle47 probabilistic circuit:
  joint correlation을 compact factor/provenance로 보존하는 exact marginal 경로다.

CBPD/RAPI:
  rule/proof에 probability와 NLL Credit를 주는 weighted logical 경로다.

Cycle269 certain answer:
  PCM의 full simplex support는 이 possible-world set에 measure 선택 규칙만 추가한 것이다.
```

PCM의 비동형점은 single prior 없이 최악 log loss를 최소화한다는 Read다. 새로 확인된 경계는 이 Read가 정보 없는
full simplex에서는 반드시 uniform이며, nonuniformity의 모든 정보가 State constraint 쪽에 이미 있어야 한다는 점이다.

## 8. 최종 판정

`NEW_MINIMAX_UNIFORMITY_BOUND__PRIOR_FREE_ROBUST_LOG_LOSS_OVER_THE_FULL_POSSIBLE_BRANCH_SIMPLEX_HAS_THE_UNIFORM_DISTRIBUTION_AS_ITS_UNIQUE_MINIMAX_READ__NONUNIFORM_PREDICTION_REQUIRES_INFORMATIVE_PROBABILITY_OR_HYPOTHESIS_CONSTRAINTS_ALREADY_OWNING_THE_SIGNAL__MARGINAL_CREDAL_SUMMARIES_DO_NOT_COMPOSE_ACROSS_UNKNOWN_CORRELATIONS__VERSION_SPACE_WEIGHTING_OR_FACTOR_PROVENANCE_REDUCES_TO_SEALED_CYCLE45_47_CBPD_FAMILIES__NO_GLIM_OWNED_WRITE_OR_CREDIT__NO_READY_CANDIDATE`

따라서 PCM 코딩·학습·CPU/GPU 실험은 실행하지 않는다.

## 9. 다음 비동형 frontier

다음에는 stochastic world prior를 두지 않고 sequential game에서 매 step probability를 선택해 calibration/regret를
보장하는 `game-theoretic defensive forecasting`을 감사한다. 관문은 arbitrary sequence에서도 point probability를
만드는 실제 양성이 relation-specific GLIM memory를 낳는지, 아니면 competitor/expert class를 공급해야 해서 Cycle45의
version-space/online learning으로 환원되는지다.

## 10. 1차 문헌

- Peter D. Grunwald, A. Philip Dawid, “Game theory, maximum entropy, minimum discrepancy and robust Bayesian decision theory,” Annals of Statistics 32(4), 2004. https://arxiv.org/abs/math/0410076
- Fabio G. Cozman, “Credal networks,” Artificial Intelligence 120(2), 2000. https://doi.org/10.1016/S0004-3702(00)00029-1

