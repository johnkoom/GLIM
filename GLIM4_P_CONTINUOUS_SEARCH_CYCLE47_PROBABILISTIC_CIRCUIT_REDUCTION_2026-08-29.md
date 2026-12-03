# GLIM4-P 연속 이론탐색 47차 — 확률회로 residual-state 환원

작성일: 2026-08-29  
상태: `FIXED_ROUTING_OR_GROWING_UNROLL_REDUCTION__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_47
```

## 중복 대조

이 후보는 cycle21의 suffix context tree, cycle26의 Boolean energy, cycle27의 Tsetlin,
cycle32의 parse forest와 달리 **정규화된 공동분포를 decomposable sum/product DAG 자체로
보존**하는지를 묻는다. 이 차이만 먼저 감사하며 기존 회로의 knob는 건드리지 않는다.

## 후보와 6개 기구

```text
State:
  GLIM bit 변수의 공동분포를 나타내는 decomposable probabilistic circuit와
  현재 prefix를 관측한 뒤 축약된 residual circuit.

Write(address, value):
  address = 시간/GLIM-choice 변수, value = 관측 branch.
  해당 literal로 circuit를 condition하고 불가능한 가지를 0으로 줄인다.

Compose(S_A, S_B):
  독립 scope는 product, 대안은 deterministic sum으로 합성하고 DAG를 공유한다.

Read(query, state):
  다음 legal branch literal을 각각 붙인 weighted model count의 비율을 읽는다.

Credit:
  exact log-likelihood로 sum weight와 structure split을 갱신한다.

LegalOutput:
  GLIM-C grammar를 logical support로 compile해 불법 문자열 확률을 정확히 0으로 둔다.
```

## 실제 장점

- 확률회로는 논리 제약을 지키면서 exact marginal/conditional을 circuit 크기에 비례해
  계산할 수 있다. https://proceedings.mlr.press/v138/dang20a.html
- PSDD는 Boolean logical support와 확률을 한 DAG에 넣고 구조도 학습할 수 있다.
  http://starai.cs.ucla.edu/papers/LiangUAI17.pdf

이는 벡터 embedding 없이 raw GLIM branch를 끝까지 literal로 유지한다.

## 환원 반례

1. 고정 길이 `T` 공동분포 회로는 새 문자가 올 때마다 새 시간변수를 붙여야 한다.
   전체 residual DAG를 보존하면 상태/모델이 문맥 길이와 함께 unroll된다.
2. 길이와 무관한 template를 재사용하면 recurrent PC/HMM/weighted automaton이고,
   유한 latent 또는 soft belief state로 돌아간다.
3. tractable decomposability는 고정 vtree/routing에 맞는 관계만 싸게 표현한다.
   관계 topology가 문장마다 달라지는 자연어에서는 routing mismatch가 난다.
4. 2026 비교 연구도 autoregressive language modeling에서 PC가 Transformer보다 뒤지며,
   fixed routing과 probability-space convex mixture를 핵심 병목으로 확인했다.
   https://arxiv.org/abs/2605.12940
5. routing을 문맥마다 자유롭게 바꾸면 parse forest/attention식 가변 graph 또는
   비tractable circuit가 된다.
6. GLIM logical support는 이미 GLIM-C가 정확히 제공한다. 그 제약을 PC에 넣는 것은
   LegalOutput을 재구현하지만 predictive relation을 추가하지 않는다.
7. structure learning이 raw prefix별 split을 계속 만들면 Boolean forest/context tree
   장부로 환원된다.

## 합성 반례

`A`와 `B`의 회로를 scope-disjoint product로만 합치면 `A`의 이름이 `B`에서 다시 쓰이는
cross-boundary dependency를 잃는다. 이를 보존하려면 separator variable/latent를 함께 넘겨야
한다. separator가 고정 작으면 recurrent-state 하한, 관계마다 늘면 frontier ledger다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  canonical GLIM choice를 literal과 logical support로 직접 쓴다.

형식 계약:
  deterministic/decomposable circuit면 exact normalization과 합법성은 강하다.
  동적 cross-boundary Compose는 작은 separator 없이는 성립하지 않는다.

공학 경로:
  aligned circuit에서는 bit-DAG와 exact inference가 가능하다.
  자연어 dependency topology에서 circuit 크기와 routing 비용의 우위는 반대 증거가 있다.

generic 부분:
  probabilistic circuit, PSDD, weighted model counting.

GLIM 고유분:
  legal support compile뿐이며 다음 관계 예측의 추가 고유분은 없다.
```

## 판정

`BLOCKED_NO_MECHANISM__PROBABILITY_DAG_DOES_NOT_CREATE_DYNAMIC_ADDRESS`.

확률회로는 벡터가 아닌 유효한 확률 표현이지만, 고정 routing이면 자연어의 가변 관계를
놓치고 자유 routing이면 기존 graph/forest/ledger로 환원된다. 코드·학습·GPU를 열지 않는다.

