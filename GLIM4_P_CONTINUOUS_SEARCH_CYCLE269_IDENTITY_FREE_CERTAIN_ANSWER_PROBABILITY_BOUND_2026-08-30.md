# GLIM4-P 연속탐색 Cycle 269 — identity-free certain answer와 확률 비식별 경계

작성일: 2026-08-30  
상태: `NEW_CERTAINTY_PROBABILITY_SEPARATION_BOUND__NO_READY_CANDIDATE`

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
  Skolem witness는 derivation address만 주며 real entity identity를 주지 않는다.

후보가 병목을 바꾸는 직접 메커니즘:
  anonymous witness의 identity를 고르지 않고 모든 admissible completion에서 공통으로 참인
  next-choice consequence만 읽는 ICAP(Identity-free Certain Answer Predictor).

직접 측정값:
  certain/ruled-out legal branch mass, natural nonlocal coverage, fallback rate,
  incremental BPC, TRUE/SHUFFLE/TOKEN ownership, theory/fact/proof total bytes.

성공 시 달라지는 것:
  entity resolution 없이도 witness-invariant relation consequence를 prediction에 사용한다.

범위 우회 방지:
  DB 응용이 아니라 general next-choice의 Read와 probability identification을 감사한다.
```

## 1. identity를 버리고도 답할 수 있는 실제 양성

불완전 DB/knowledge state `D`와 rule set `Sigma`가 허용하는 complete worlds를 `Mod(D,Sigma)`라 하자.
query `q`의 standard certain answer는 모든 completion의 답에 공통인 부분이다.

`Cert(q,D,Sigma) = intersection_{W in Mod(D,Sigma)} q(W)`

예를 들어 `Person(a) -> exists y Parent(a,y)`가 있으면 y가 누구인지는 몰라도
`exists y Parent(a,y)`는 모든 model에서 참이다. 따라서 Skolem null의 point identity를 해결하지 않고도
witness-invariant property를 vector 없이 exact read할 수 있다.

data-exchange 문헌의 universal solution은 가능한 solution 전체를 대표하고, 일정 query class에서는 canonical
universal solution을 평가해 certain answers를 얻을 수 있다. 이는 Cycle268의 anonymous witness를 버릴 수 있는
정확한 query semantics다.

## 2. certain answer는 next-choice probability가 아니다

다음 GLIM legal branch 집합을 `B`, branch `b`가 다음에 선택되는 proposition을 `q_b`라 하자.
mutually exclusive next-choice에서 `q_b`가 certain true이면 모든 admissible world가 b를 선택한다. 그러나 서로
다른 branches `b,c`를 선택하는 worlds `W_b,W_c`가 모두 허용되면 어느 branch도 certain true가 아니다.

더 강하게, possible-world **집합**만으로는 확률이 식별되지 않는다. 같은 `Mod(D,Sigma)` 위에

`mu_lambda = lambda delta_(W_b) + (1-lambda) delta_(W_c)`

를 놓으면 `lambda`를 바꾸면서 knowledge와 possible worlds를 그대로 둔 채 `P(q_b)`를 0과 1 사이 어디로든
바꿀 수 있다. full support를 강제해도 0과 1에 임의로 가깝게 만들 수 있다.

따라서 logic이 제공하는 것은 다음뿐이다.

```text
certain true:  확률 1로 강제 가능
certain false: 확률 0으로 mask 가능
otherwise:     probability unidentified
```

natural language next choice는 동일 의미 안에서도 어휘·문체·어순 대안이 많다. 대부분 `otherwise`에 들어가면
ICAP은 general predictor가 아니라 hard semantic constraint sidecar다.

## 3. 확률을 추가하는 순간 이미 닫힌 계열로 돌아간다

possible worlds에 tuple/world probability를 주면 probabilistic database가 된다. query probability는 world
distribution의 질량합이고, 일반 probabilistic query evaluation은 weighted model counting과 연결된다.

가능한 보완은 모두 기존 계열이다.

| 보완 | 환원 |
|---|---|
| world/tuple마다 scalar probability | probabilistic DB / weighted model counting |
| rule proof마다 weight | CBPD/RAPI/DeepProbLog |
| decomposable circuit로 exact marginal | Cycle47 probabilistic circuit |
| empirical next count | context tree·ledger·predictive quotient |
| dense latent world posterior | vector model |

Cycle47은 exact normalized probabilistic circuit도 dynamic address를 만들지 못했고, 고정 routing이면 관계를 놓치며
가변 routing이면 forest/ledger가 된다고 봉인했다. CBPD/RAPI는 weighted proof Read와 NLL Credit를 이미 정의했지만
raw predicate/query birth와 natural mass가 막혔다. 따라서 `certain answer + weight`는 새 알고리즘이 아니다.

## 4. certain summary의 합성 반례

full facts와 fixed positive rules를 보존하면 chase closure Compose를 쓸 수 있다. 하지만 각 segment의 certain output
요약만 보존하면 합성되지 않는다.

```text
fixed rule: R(x,y) and S(y) -> T(x)
A: R(a,b)
B: S(b)
```

A와 B 어느 쪽도 단독으로 `T(a)`를 certain answer로 내지 않는다. `A union B`에서는 새 cross-segment proof가
생겨 `T(a)`가 certain이 된다. 그러므로

`CertSummary(A union B)`는 `CertSummary(A), CertSummary(B)`만으로 복원되지 않는다.

Compose를 닫으려면 base facts, join keys, proof frontier 또는 full universal solution을 상태에 남겨야 한다.
이는 Cycle268 chase/RAPI proof ledger다. identity를 quotient해도 relation evidence 저장량은 사라지지 않는다.

## 5. ICAP 여섯 메커니즘 감사

### State

fixed/learned theory `Sigma`, incomplete base facts, universal solution/core 또는 model-set representation,
query/proof indexes, GLIM-C legal state. certain answers만 남기면 Compose가 깨지고, 충분한 facts/proofs를 남기면
state가 data와 함께 자란다.

### Write(address, value)

raw observation을 grounded fact로 기록하고 constraint를 추가한다. anonymous witness identity는 피하지만 predicate,
argument role, scope, entity constant를 raw GLIM에서 만드는 문제는 그대로다.

### Compose(S_A, S_B)

full facts+fixed positive rules에서는 closure recomputation으로 가능하다. certain-output 요약끼리의 합성은 위
cross-proof 반례로 불가능하다. EGD conflict와 possible-world inconsistency도 별도 보존해야 한다.

### Read(query, state)

각 legal branch proposition이 모든 completion에서 참/거짓인지 판정한다. witness-invariant Boolean consequence에는
정확하지만 non-certain branches를 순위화하지 못한다.

### Credit

observed next branch는 rule entailment의 정오를 반증할 수 있으나, non-certain world들의 상대 probability에는
credit를 주지 않는다. 확률 weight/NLL를 추가하면 weighted proof/model 계열로 환원된다. finite corpus에서 learned
constraint를 future law로 인증할 수도 없다.

### LegalOutput

certain-false branch를 0으로 mask하고 GLIM-C legal set 안에서 재정규화할 수 있다. 하지만 남은 branch probability를
제공할 fallback이 필요하다. ICAP 단독으로는 mass-1 joint distribution을 일반적으로 정하지 못한다.

### 판정

identity-free logical Read는 성립한다. general probabilistic prediction, raw Write, compact Compose, learnable Credit가
동시에 닫히지 않는다.

## 6. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  불필요한 point identity를 버리고 query에 필요한 invariant만 보존한다.

검증된 성공원리 B:
  exact rule consequence와 illegal branch 제거는 결과를 바꾸지 않는 compiler-style 불변량이다.

사용하는 GLIM 근본 구조:
  raw legal branch를 query proposition과 output support로 유지한다.
  semantic predicate와 completion set은 GLIM grammar가 주지 않는다.

형식 계약:
  certain=true/false 판정의 soundness, model nonemptiness, cross-segment closure,
  GLIM-C illegal mass 0과 최종 probability mass 1.

공학 경로:
  certain mask가 많은 branch를 싸게 제거하면 inference 절약 가능하다.
  universal solution/proof/index/model-count 비용과 fallback predictor를 모두 합산한다.

generic 부분:
  incomplete DB, possible worlds, certain answers, chase, conjunctive query.

GLIM 고유분:
  canonical proper-part가 natural semantic constraints를 controls보다 짧게 ground하고 더 많은 branch를 안전하게
  제거하는 부분만 인정한다.

미확인:
  natural nonlocal certain-mask mass와 TRUE ownership이 실질적인가.
```

## 7. matched TRUE/SHUFFLE/TOKEN

세 arm에 같은 grounded facts, `Sigma`, universal solution, query set을 주면 같은 certain answers를 낸다.
이는 incomplete-DB semantics의 양성이지 GLIM ownership이 아니다. GLIM-C legal mask도 세 arm이 같은 codeword
multiset/executor를 쓰면 공유한다.

TRUE 소유권은 raw C/J/T proper-part가 external schema 없이 semantic certain constraints를 만들고,
`TRUE−max(SHUFFLE,TOKEN) ≥0.03 BPC`, nonlocal affected mass `≥5%`, 더 낮은 total proof/fallback cost를
동시에 보일 때만 인정한다. 현재 권위 증거는 이 gate 아래다.

## 8. 과거 계보 환원

```text
Cycle228 identity-free relation-type Aggregate:
  identity를 버린 finite type prior는 content를 합쳐 Z-only/class n-gram으로 끝났다.

Cycle268 Skolem witness closure:
  ICAP이 Compose에 필요한 full facts/proofs는 그대로 이 상태다.

Cycle47 probabilistic circuit:
  unidentified branches에 exact probabilities를 넣는 회로 경로는 이미 닫혔다.

CBPD/RAPI:
  weighted logical proof와 NLL Credit는 이미 정의됐고 raw grounding/natural mass가 blocker다.
```

ICAP의 비동형점은 anonymous identity를 완전히 quotient한 Boolean certain Read다. 그러나 이는 새 probabilistic
state algebra가 아니라 기존 proof state의 제한된 read semantics다.

## 9. 최종 판정

`NEW_CERTAINTY_PROBABILITY_SEPARATION_BOUND__CERTAIN_ANSWERS_REMOVE_ANONYMOUS_WITNESS_IDENTITY_BY_INTERSECTING_QUERY_RESULTS_OVER_ALL_COMPLETIONS__A_POSSIBLE_WORLD_SET_WITHOUT_A_MEASURE_DOES_NOT_IDENTIFY_NEXT_CHOICE_PROBABILITIES__NONCERTAIN_BRANCHES_CAN_RECEIVE_ARBITRARY_MASS_UNDER_DIFFERENT_MEASURES__CERTAIN_OUTPUT_SUMMARIES_ARE_NOT_COMPOSITIONAL_ACROSS_NEW_JOINS__RAW_GROUNDING_AND_RULE_BIRTH_REMAIN_UNSOLVED__NO_READY_CANDIDATE`

```text
맞음:
  anonymous witness를 특정하지 않고도 모든 completion이 동의하는 relation consequence를 읽을 수 있다.

틀림:
  certain answers만으로 natural next-choice 확률분포가 나온다.
  identity를 quotient하면 relation proof/fact state도 함께 사라진다.

미확인:
  raw GLIM이 controls보다 많은 high-mass semantic branch를 sound하게 certain-false로 제거하는가.

실행:
  코드·학습·CPU·GPU 0회. READY_FOR_APPROVAL 아님.
```

## 10. 다음 비동형 frontier — prior-free credal/minimax Read

world weight를 학습하면 Cycle47/CBPD/RAPI로 돌아간다. 다음에는 임의 prior를 넣지 않고 compatible world들의
**확률 구간(credal set)**을 유지한 뒤, worst-case log loss를 최소화하는 하나의 normalized legal distribution을
선택할 수 있는지 감사한다.

이 방향은 Boolean intersection만 내는 ICAP과 달리 non-certain alternatives를 game-theoretic하게 다룬다. 관문은
다음 셋이다.

1. minimax distribution이 단순 uniform possible-set 또는 Cycle45 version-space predictor로 환원되는가.
2. credal state와 cross-segment intersection이 compact하게 Compose되는가.
3. raw GLIM proper-part가 uncertainty set을 matched controls보다 실제로 줄이는가.

weighted model/circuit의 재실행은 금지하고, prior-free robust decision rule의 비동형성만 감사한다.

## 11. 1차 출처와 내부 경계

### 1차 출처

- Imieliński & Lipski, *Incomplete Information in Relational Databases*: https://cs.uwaterloo.ca/~david/tud/il84.pdf
- Fagin, Kolaitis, Miller, Popa, *Data exchange: Semantics and query answering*: https://research.ibm.com/publications/data-exchange-semantics-and-query-answering
- Libkin, *Certain answers as objects and knowledge*: https://www.sciencedirect.com/science/article/pii/S0004370215001708
- Suciu, *Probabilistic Databases for All*: https://homes.cs.washington.edu/~suciu/gems-of-pods-2020.pdf

### 내부 경계

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE45_VERSION_SPACE_COMPRESSION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE47_PROBABILISTIC_CIRCUIT_REDUCTION_2026-08-29.md`
- `GLIM4_P_CBPD_PRE_EXPERIMENT_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE82_REVERSIBLE_PREDICATE_INVENTION_SYNTHESIS_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE228_RELATION_TYPE_AGGREGATE_REPEAT_BLOCK_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE268_SKOLEM_WITNESS_PROVENANCE_AND_IDENTITY_BOUND_2026-08-30.md`

