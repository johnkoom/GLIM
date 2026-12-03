# GLIM4-P 연속탐색 Cycle 285 — bounded-treewidth separator interface 경계

작성일: 2026-08-30  
상태: `NEW_BOUNDED_TREEWIDTH_CONDITIONAL_POSITIVE__ONLINE_QUERY_FRONTIER_AND_ENDPOINT_ALIGNMENT_BLOCK_GLIM_P__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL·실패 비반복 잠금

목표는 GLIM 문자→비트와 합법 실행·조립을 보존하면서 동적 의미관계를 학습·보존·선택 읽는 일반 예측기관이다.
이번 감사는 Cycle284의 sparse generator graph 전체를 들고 다니지 않고, 작은 separator message만으로 내부를 exact하게
소거·합성할 수 있는지를 묻는다.

```text
금지된 우회:
  supplied semantic graph/decomposition을 GLIM 발견으로 계산
  separator 폭 w만 세고 topology·factor·route 총비용 누락
  직접 다시 물을 수 있는 interior value를 marginal 하나로 대체
  generic junction tree를 새 GLIM 알고리즘으로 재명명
  코드·학습·CPU/GPU 실행
```

## 1. 실제 조건부 양성

변수 alphabet 크기가 `Q`이고 width `w`인 tree decomposition과 local factor가 **이미 주어지면**, variable elimination 또는
junction-tree message passing으로 exact marginal을 계산할 수 있다. 각 bag은 최대 `w+1`개 변수를 포함하므로 일반적인
separator/bag table은 최대

```text
Q^(w+1) entries
```

를 가진다. 고정 `Q,w`에서는 전체 bag 수에 선형인 계산이 가능하지만 `w`에는 지수적이다. 이것은 분명한 양성이다.

두 subgraph의 공통 separator 변수 identity와 cross factor가 주어졌다면 factor를 곱하고 내부 변수를 sum/max-eliminate하는
Compose도 성립한다. 즉 bounded treewidth는 **supplied graphical model의 exact inference 구조**를 개선한다.

그러나 제거되는 것은 query에 불필요한 내부 계산이지, source에서 관측된 모든 realized value·factor·topology가 아니다.
전체 local factor와 decomposition은 여전히 graph 크기에 따라 자라며, message table도 `O(w)` bit가 아니다.

## 2. interior 소거가 보존하는 것

separator `S`와 interior `I`가 있고 future가 `I`와 조건부로 `S`를 통해서만 상호작용한다고 하자. `I`를 소거한
message

```text
m(S) = sum_I product_f f(I,S)
```

는 boundary query에 대한 충분통계가 된다. 그러나 이는 허용 query가 `S` 바깥의 제거된 개별 변수를 직접 다시 묻지 않을
때뿐이다.

제거된 변수 `x`의 두 realized value가 같은 `m(S)`를 만들지만 future가 `Read(x)`를 요구하면 답은 달라진다. `x`의 value와
주소, 또는 source/query 양쪽에서 계산되는 reconstruction law를 남기지 않은 상태는 두 history를 구별할 수 없다.

따라서 arbitrary later point query에는 다음 중 하나가 필요하다.

```text
- x의 realized value와 query route
- x를 unique하게 복원하는 bounded seed/law
- x가 다시는 query되지 않는 exact close certificate
```

첫째는 Cycle281 INDEX 장부, 둘째는 Cycle282 generative constraint, 셋째는 Cycle174 predictive erasure로 환원된다.

## 3. offline treewidth와 online streaming 폭은 다르다

treewidth는 좋은 elimination order를 자유롭게 고른 offline graph 폭이다. autoregressive GLIM은 이미 정해진 문자 순서의
prefix/suffix cut에서 상태를 전달해야 한다. 그 cut를 가로지르는 future-live endpoint 수는 vertex separation/pathwidth가
정한다.

tree는 treewidth 1이지만 chronological order가 subtree를 닫아 주지 않으면 여러 endpoint가 동시에 cut를 가로지를 수 있다.
그러므로

```text
small treewidth != small online live frontier
```

이다. 미래 edge와 query를 모르면 지금 어떤 bag을 안전하게 제거할지도 모른다. arbitrary text order에서는 전체 graph의
treewidth보다 현재 source order에 맞춘 path decomposition 또는 last-use 증명이 필요하다.

## 4. Compose의 endpoint 정렬 하한

segment A와 B가 같은 모양의 local separator table을 가져도 A의 boundary 변수와 B의 변수를 SAME으로 붙일지 SWAP해서
붙일지에 따라 global cross-query 답은 달라질 수 있다. exact Compose에는 최소 다음 정보가 있어야 한다.

```text
- shared variable identity map
- cross-boundary factor/edge
- source와 query에서 동일하게 재계산되는 canonical correspondence
```

이를 빼면 서로 다른 coupling이 같은 local state에 합쳐진다. 이를 넣으면 endpoint map과 boundary ledger가 돌아온다.
또 arbitrary segment boundary가 여러 bag을 자르면 interface 크기는 global treewidth가 아니라 그 실제 cut frontier다.

## 5. GLIM 형식 계약

```text
State:
  GLIM-C legal state + graph/decomposition + active separator identities
  + factor/message table + 아직 query-live인 interior value/route.

Write(address,value):
  raw GLIM occurrence를 semantic variable/factor에 대응시키고 bag potential을 갱신한다.
  이 semantic topology·identity의 자생 법칙이 현재 없다.

Compose(S_A,S_B):
  shared separator identity와 cross factor를 정렬한 뒤 factor를 곱하고,
  query-dead임이 증명된 interior만 제거한다.

Read(query,state):
  query variable이 live bag에 있거나 bounded law로 unique reconstructible해야 exact하다.

Credit:
  factor/message의 next-choice loss와 graph·decomposition·route description bits를 함께 센다.
  sum-product 미분 자체는 generic하며 semantic graph를 발견하지 않는다.

LegalOutput:
  GLIM-C legal branch 전체에서 exact normalization. 이 부분만 GLIM 고유로 이미 닫혀 있다.
```

GLIM의 240-state legal program DAG는 초·중·종성 조립과 합법 비트 경로의 작은 orthographic state를 준다. 그러나 dynamic
semantic variable, factor topology, cross-segment endpoint identity는 주지 않는다. GLIM choice event를 변수로 쓰면 작은
tree decomposition은 철자·합법 branch만 설명하고, 일반 의미관계 기억은 설명하지 못한다.

## 6. 성공원리·공학적 비용

```text
검증된 성공이유:
  조건부 독립이 참이면 separator는 interior의 future effect를 exact하게 모은다.
  supplied bounded width이면 전체 joint enumeration 대신 local elimination이 가능하다.

실패하지 않기 위한 조건:
  factor/decomposition을 입력으로 숨기지 않는다.
  table entries, precision, topology, endpoint map, live payload, query route를 total state에 포함한다.
  interior 삭제 전 future direct query 불가능성을 증명한다.

GLIM proper-part가 맡을 수 있는 부분:
  exact legal output과 orthographic program state.

아직 없는 부분:
  raw 문자비트에서 semantic graph와 decomposition을 낳는 Write,
  TOKEN/SHUFFLE보다 작은 online frontier,
  arbitrary point Read를 보존하는 GLIM-owned close law.
```

따라서 이 방향은 inference engine으로는 유효하지만 GLIM-P의 기억 발명으로는 아직 아니다. 벡터를 쓰지 않아도 generic
factor table과 topology ledger를 쓰므로, 문자비트 구조가 의미 장부를 줄였다는 증거도 없다.

## 7. 과거 실패계열 환원

```text
factor graph / sum-product      -> Cycle26
probabilistic parse forest      -> Cycle32
predictive sufficient quotient  -> Cycle174·278
online live frontier / INDEX    -> Cycle281
constraint realization entropy  -> Cycle282
sparse topology·route ledger     -> Cycle284
```

이번 새 진전은 두 경계를 분리한 것이다.

1. bounded treewidth는 supplied model의 exact inference 복잡도를 total graph size에서 separator table로 국소화한다.
2. arbitrary later point Read와 chronological Compose가 요구하는 realized payload·endpoint frontier는 treewidth만으로 소거되지
   않는다.

## 8. 판정

```text
맞음:
  supplied width-w decomposition과 aligned factors 아래 exact local elimination/Compose가 가능하다.

틀림:
  treewidth w이면 총 상태가 O(w) bit가 된다.
  interior를 marginalize해도 그 interior의 arbitrary later point query를 exact하게 답할 수 있다.
  small offline treewidth가 raw source order의 small online frontier를 보장한다.

미확인:
  canonical GLIM proper-part가 natural text semantic graph의 treewidth 또는 chronological separator를
  TOKEN/SHUFFLE보다 작고 정확하게 만든다.
```

최종 판정은

`NEW_BOUNDED_TREEWIDTH_SEPARATOR_BOUND__A_SUPPLIED_WIDTH_W_TREE_DECOMPOSITION_SUPPORTS_EXACT_LOCAL_ELIMINATION_AND_COMPOSITION_WITH_SEPARATOR_TABLES_OF_SIZE_UP_TO_Q_TO_THE_W_PLUS_1__THIS_REDUCES_INFERENCE_DEPENDENCE_ON_TOTAL_GRAPH_SIZE_BUT_DOES_NOT_ERASE_THE_O_N_FACTOR_TOPOLOGY_OR_REALIZED_PAYLOAD__ELIMINATING_AN_INTERIOR_VARIABLE_PRESERVES_ONLY_QUERIES_CONDITIONALLY_MEDIATED_BY_THE_SEPARATOR__AN_ARBITRARY_LATER_POINT_QUERY_TO_THAT_VARIABLE_REQUIRES_ITS_VALUE_AND_ROUTE_OR_A_RECONSTRUCTION_LAW_AND_REDUCES_TO_INDEX__SMALL_OFFLINE_TREEWIDTH_DOES_NOT_IMPLY_SMALL_CHRONOLOGICAL_PATHWIDTH_OR_VERTEX_SEPARATION__EXACT_SEGMENT_COMPOSE_REQUIRES_ALIGNED_SEPARATOR_VARIABLE_IDENTITIES_AND_CROSS_FACTORS__GLIM_C_SUPPLIES_ONLY_ORTHOGRAPHIC_LEGAL_STATE_NOT_SEMANTIC_FACTOR_TOPOLOGY__THE_ROUTE_REDUCES_TO_FACTOR_GRAPH_PREDICTIVE_QUOTIENT_AND_LIVE_FRONTIER_FAMILIES__NO_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

이다. 코드·학습·CPU/GPU는 실행하지 않는다.

## 9. 다음 비동형 관문

Cycle281의 `미래를 봐야 아는 last occurrence`와 달리, source syntax 자체가 semantic resource의 마지막 사용을 증명하면 exact
삭제가 가능할 수 있다. 다음에는 **linear/affine resource ownership certificate**를 감사한다.

```text
가설:
  GLIM-C의 실행·조립 흔적이 semantic value의 ownership·consume·close를 raw prefix에서 검증하여,
  미래 oracle 없이 장부 항목을 안전하게 지우고 Compose interface를 줄인다.

즉시 실패 조건:
  close marker를 외부 parser/teacher가 공급
  orthographic 글자 종료를 semantic lifetime 종료로 혼동
  unrestricted natural language의 재언급·복사를 금지
  단순 reference counting/register cache 재명명
```

local 문서에서 linear/affine/ownership/last-use 계열 선행 Cycle은 발견되지 않았다. 이론 감사를 먼저 하고 구현은 하지 않는다.

## 1차 출처

- Lauritzen & Spiegelhalter, *Local Computations with Probabilities on Graphical Structures and Their Application to Expert Systems* (1988):
  https://doi.org/10.1111/j.2517-6161.1988.tb01721.x
- Korhonen & Parviainen, *Exact Learning of Bounded Tree-width Bayesian Networks* (2013):
  https://proceedings.mlr.press/v31/korhonen13a.html
- Ellis, Sudborough & Turner, *The Vertex Separation and Search Number of a Graph*:
  https://webhome.cs.uvic.ca/~jellis/trees.html

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE26_GLOBAL_BOOLEAN_ENERGY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE32_PROBABILISTIC_PARSE_FOREST_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE174_EXACT_ONLINE_ERASURE_EQUIVALENCE_AND_APPROXIMATE_RETENTION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE278_IDENTITY_FREE_SOFT_PARTITION_PREDICTIVE_QUOTIENT_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE281_SESSION_WIDTH_LAST_OCCURRENCE_INDEX_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE282_LOCAL_CONSTRAINT_REALIZATION_ENTROPY_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE284_SPARSE_GENERATOR_PATH_ALGEBRA_BOUND_2026-08-30.md`
