# GLIM4-P 연속탐색 Cycle 280 — 관계 교환가능성의 끝점·incidence 정보경계

작성일: 2026-08-30  
상태: `NEW_ENDPOINT_INCIDENCE_QUOTIENT_BOUND__GRAPH_MODEL_POSITIVE__NO_READY_CANDIDATE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. 잠금

- 기본 GOAL은 유지한다: GLIM 문자→비트 직접 치환과 합법 실행·조립이 vector preprocessing에서
  사라지지 않는 일반 예측기관을 찾는다.
- `State / Write / Compose / Read / Credit / LegalOutput`을 모두 닫기 전에는 후보가 아니다.
- matched `TRUE / SHUFFLE / TOKEN`과 총 상태·장부·탐색량을 함께 비교한다.
- graphon latent state, supplied semantic graph, SBM/HBR, FCG multihop, exact edge ledger를 새 이름으로
  재실행하지 않는다.
- 이번 Cycle은 문헌·수학·과거실패 감사다. 코드·학습·CPU/GPU 실험은 0회다.

## 1. 질문

Cycle279의 feature allocation은 한 occurrence의 다중 membership까지 허용했지만 binary incidence matrix와
feature interaction law를 요구했다. 그렇다면 object-feature membership를 버리고 relation tuple 또는 edge 자체를
기본 관측단위로 두는 relational exchangeability, graphon, graphex가 raw GLIM 흐름의 동적 관계를 직접
Write·Compose·Read할 수 있는가?

## 2. 문헌에서 확인된 실제 양성

### 2.1 관계를 직접 관측단위로 삼을 수 있다

관계 교환가능성은 element label이 아니라 relation label의 순서를 바꿔도 법칙이 불변인 구조를 다룬다.
edge-exchangeable network에서는 edge/interaction가 통계 단위이고 sparse 또는 power-law network도 허용된다.
이는 unary feature allocation과 실제로 다른 양성이다.

### 2.2 vertex exchangeability와 graphon

무방향 simple graph의 vertex-exchangeable law는 graphon `W`와 독립 latent 변수로 다음처럼 표현된다.

```text
U_i ~ Uniform[0,1]
X_ij | W,U_i,U_j ~ Bernoulli(W(U_i,U_j))
```

즉 pair relation을 직접 생성하지만 각 vertex의 latent `U_i`, pair incidence `X_ij`, 임의 함수 `W`가 필요하다.
step-function `W`는 stochastic block model로 환원되고 일반 `W`는 무한차원 함수 parameter다.

### 2.3 sparse graphex/CRM

고전 vertex-exchangeable adjacency-array 모형은 비퇴화 극한에서 dense 쪽으로 가는 문제가 있다.
graphex와 exchangeable random measure는 graph를 `R_+^2` 위 point process/random measure로 표현해 sparse graph를
허용한다. sparsity 해결은 실재한다.

### 2.4 order-of-appearance canonical labels

edge-exchangeable 모델은 임의 vertex 이름을 제거한 뒤 vertex를 최초 등장순서로 canonical relabel할 수 있다.
그러나 canonical selection function 자체가 각 edge를 두 endpoint label에 대응시킨다. 즉 이름을 정규화했을 뿐
edge incidence를 제거하지 않는다.

## 3. 새 정보하한 — 이름 몫과 incidence는 다르다

`N`개의 vertex가 있는 undirected simple graph에서 가능한 edge slot 수는

```text
L = binom(N,2)
```

이고 정확히 `m`개 edge를 가진 labeled graph 수는 `binom(L,m)`이다. vertex 이름의 모든 permutation으로 몫내도
한 isomorphism class에 들어갈 labeled graph 수는 최대 `N!`이므로 unlabeled class 수는 적어도

```text
binom(binom(N,2),m) / N!
```

이다. 따라서 서로 다른 class가 future query에서 다른 답을 내면 exact State+route는 최소

```text
max(0, log2 binom(binom(N,2),m) - log2(N!))
```

bit의 구별정보를 가져야 한다.

이 하한은 이미 vertex-name permutation을 제거한 뒤의 값이다. exchangeability는 arbitrary name cost를 줄일 수 있지만
어떤 endpoint pair가 연결됐는가라는 incidence information을 없애지 못한다.

raw GLIM의 source occurrence 순서가 later query의 anchor라면 occurrence→entity correspondence까지 보존해야 하므로
실제 point-selective Read는 이 몫보다 강한 정보를 요구한다.

## 4. endpoint를 지우면 selective Read가 사라진다

6개의 anonymous vertex에서 다음 두 graph를 보자.

```text
G1 = cycle C6
G2 = disjoint union of two triangles
```

두 graph는 모두 vertex 수 6, edge 수 6, 모든 degree 2다. endpoint incidence를 degree/count aggregate로 지우면
같아지지만 connectivity, triangle, path query의 답은 다르다.

반대로 later query가 특정 source occurrence `o`의 이웃을 묻는다면 다음 둘 중 하나가 필요하다.

1. `o → vertex` correspondence와 그 vertex의 edge incidence를 보존한다.
2. correspondence를 버리고 해당 query를 수행하지 못한다.

즉 anonymous relation law와 occurrence-selective semantic Read 사이에는 endpoint route가 반드시 남는다.

## 5. raw GLIM에서의 가장 강한 후보 RER

가칭 `RER = Relational Exchangeable Router`를 가장 강하게 세운다.

### State

```text
GLIM-C legal state
+ latent/canonical entity nodes
+ relation tuple or edge multiset
+ graphon/graphex/edge-paintbox law
+ source-occurrence→endpoint correspondence
+ query route and cross-segment alignment state
```

law parameter는 작을 수 있으나 observed nodes, incidences, correspondence는 relation 수와 함께 자란다.

### Write

현재 raw span에서 relation arity, endpoint occurrence, endpoint coreference를 정한 뒤 edge/tuple을 append하거나 count를
갱신한다. 문헌의 graph model은 이미 graph 또는 interaction endpoint가 관측됐다고 가정한다. raw GLIM bit는 entity,
coreference, semantic edge type을 직접 공급하지 않는다.

### Compose

segment A/B가 global endpoint ID를 공유하면 graph union이 가능하다. 공유하지 않으면 latent vertex permutation/alignment
posterior가 필요하다. A와 B 사이의 cross-boundary edge는 local graph 두 개만으로 복구되지 않는다.

따라서 exact Compose에는 다음 중 하나가 필요하다.

- global endpoint ID/key
- raw cross-boundary evidence
- alignment/coupling posterior
- 모든 candidate correspondence ledger

### Read

관측 endpoint tuple에는 direct edge lookup이 가능하고 graphon/graphex law는 unseen edge probability를 줄 수 있다.
하지만 raw query가 target entity 또는 endpoint를 다시 ground하지 못하면 point-selective Read가 닫히지 않는다.

### Credit

next-choice NLL은 graph law parameter를 학습할 수 있다. 그러나 같은 prefix와 next symbol에 양립하는 여러 entity
alignment/edge parse 가운데 실제 semantic endpoint를 단독으로 식별하지 않는다. 이 posterior를 보존하면 기존
association/alignment growth 문제로 돌아간다.

### LegalOutput

edge score 또는 lookup 결과를 GLIM-C legal branch mask에서 공동 정규화하면 통과한다. 이는 조건부 통과다.

## 6. 과거 실패사 환원

| 이번 구성요소 | 가장 가까운 봉인 계열 | 같은 핵심 상태/실패 |
|---|---|---|
| supplied predicate/entity graph | Cycle29 lifted orbit | grounding 선공급 |
| sparse typed edges | Cycle67 FCG relation graph | edge ledger·path query |
| unseen edge probability | Cycle69 no-free-lunch | GLIM-owned prior 부재 |
| graph neighborhood quotient | Cycle80 RCR/WL | supplied edge의 후단 정규화 |
| step graphon | Cycle128/137 HBR | block relation model |
| occurrence target key | Cycle266 future key | raw two-sided grounding 부재 |
| endpoint correspondence posterior | Cycle278/279 | association/incidence state 성장 |

비동형 양성은 **relation tuple 자체를 statistical unit으로 삼는 것**과 **sparse exchangeable graph law**다.
하지만 GLIM 후보가 필요로 한 missing mechanism인 raw endpoint birth, occurrence correspondence, inverse query route는
새로 생기지 않았다.

## 7. GLIM 근본·형식·공학 대조

```text
근본 구조:
  GLIM proper-part와 occurrence order는 exact form anchor를 준다.
  semantic entity identity와 relation endpoint는 주지 않는다.

형식 계약:
  endpoint가 공급되면 graph union, edge lookup, exchangeable prediction은 정의 가능하다.
  endpoint가 공급되지 않으면 Write/Compose/Read가 동시에 닫히지 않는다.

공학 경로:
  graphex는 sparse edge 수를 허용하고 parameter를 작게 할 수 있다.
  node/edge/incidence/correspondence total bytes는 별도이며 fixed state가 아니다.

generic 부분:
  graphon, graphex, CRM, edge exchangeability, canonical relabeling.

GLIM 고유분:
  canonical form parts가 endpoint residual을 matched controls보다 낮춘다는 자연증거.
  현재 확인된 값은 기존 FCG의 +0.009771/+0.012238 BPC로 등록선보다 작다.

미확인:
  raw C/J/T proper-part가 semantic endpoint와 inverse query를 고질량으로 공동식별하는가.
```

## 8. matched TRUE/SHUFFLE/TOKEN 관문

```text
공통:
  동일 node/edge budget, graph law class, endpoint candidates, alignment search,
  route/index/residual bytes, likelihood update, compute budget.

TRUE:
  canonical GLIM proper-part와 legal partial execution으로 endpoint/edge proposal.

SHUFFLE:
  code length, exposure, hierarchy/group-size multiset이 같은 permuted parts.

TOKEN:
  동일 raw occurrence/subsequence identity와 동일 graph learner.

필수 성공:
  far legal-choice affected mass >= 5%
  TRUE local/body gain >= 0.05 BPC
  TRUE - max(SHUFFLE,TOKEN) >= 0.03 BPC
  law+nodes+edges+alignment+route 총 prequential bits 감소
  endpoint-permute/edge-permute/query-anchor-remove 절제가 예상대로 붕괴
```

문헌의 graph 결과는 raw GLIM matched control을 측정하지 않았다. 현재 실행할 후보가 아니다.

## 9. 최종 판정

```text
State       = RELATION LAW VALID / NODE EDGE CORRESPONDENCE GROWS
Write       = OBSERVED ENDPOINT TUPLE PASS / RAW SEMANTIC ENDPOINT BIRTH FAIL
Compose     = SHARED GLOBAL NODE ID PASS / LATENT ALIGNMENT AND CROSS EDGE FAIL
Read        = GROUNDED EDGE QUERY PASS / RAW OCCURRENCE SELECTIVITY FAIL
Credit      = GRAPH LIKELIHOOD UPDATE PASS / ENDPOINT SEMANTICS NOT IDENTIFIED
LegalOutput = PASS_BY_GLIM-C

relational statistical unit = VALID_NONFEATURE_POSITIVE
sparse graphex law = VALID_SPARSITY_POSITIVE
exchangeability removes incidence = FALSE
order-of-appearance label removes correspondence = FALSE
new GLIM-owned state invariant = NONE
READY_FOR_APPROVAL = NO
```

판정문:

```text
NEW_RELATIONAL_EXCHANGEABILITY_ENDPOINT_INFORMATION_BOUND__EXCHANGEABLE_GRAPH_ARRAY_AND_EDGE_MODELS_DIRECTLY_MODEL_RELATION_TUPLES_AND_GRAPHEX_CRM_LAWS_ALLOW_SPARSE_NETWORKS__EXCHANGEABILITY_REMOVES_ARBITRARY_VERTEX_NAMES_BUT_NOT_EDGE_INCIDENCE_OR_ENDPOINT_CORRESPONDENCE__AN_N_VERTEX_M_EDGE_GRAPH_HAS_AT_LEAST_LOG2_BINOMIAL_BINOMIAL_N_2_M_MINUS_LOG2_N_FACTORIAL_QUERY_DISTINCT_UNLABELED_BITS__ALDOUS_HOOVER_GRAPHONS STORE_LATENT_VERTEX_VARIABLES_AND_A_GENERIC_EDGE_FUNCTION__STEP_GRAPHONS_REDUCE_TO_SBM_HBR_AND_EXACT_EDGES_TO_A_LEDGER__GRAPHEX_AND_EDGE_EXCHANGEABLE_MODELS_ASSUME_OBSERVED_ENDPOINT_TUPLES__ORDER_OF_APPEARANCE_CANONICAL_LABELS_NORMALIZE_NAMES_BUT_RETAIN_A_SELECTION_FUNCTION_FROM_EACH_EDGE_TO_ITS_ENDPOINTS__RAW_GLIM_DOES_NOT_SUPPLY_ENTITY_NODES_COREFERENCE_OR_TWO_SIDED_QUERY_ROUTE__SEGMENT_COMPOSE_REQUIRES_GLOBAL_ENDPOINT_IDS_OR_ALIGNMENT_POSTERIOR_AND_CROSS_BOUNDARY_EDGES__NO_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE
```

상태는 `NEW_ENDPOINT_INCIDENCE_QUOTIENT_BOUND__GRAPH_MODEL_POSITIVE__NO_READY_CANDIDATE`다.
코드·학습·CPU/GPU를 열지 않는다.

## 10. 다음 비동형 감사

graph prior가 실패한 직접 원인은 endpoint를 원래부터 관측한다고 가정한 것이다. 다음에는 임의 global entity ID 대신
**relation 등장순서와 bounded live slots만 보존하는 streaming relational event algebra**를 감사한다.

이는 이미 감사한 nominal/register automaton을 그대로 재시도하지 않는다. 통과하려면 register 수를 고정하는 것이 아니라,
GLIM legal partial execution이 자연말뭉치에서 오래된 endpoint를 자동 소거해도 future next-choice가 변하지 않는
**measured finite-live-width law**를 먼저 보여야 한다.

```text
다음 질문:
  semantic relation stream의 exact predictive state가 total entity 수가 아니라
  동시에 살아 있는 endpoint frontier width에만 의존하는가.

비동형 관문:
  - raw occurrence에서 relation open/close event가 parser 없이 정의
  - forgotten endpoint 두 history가 모든 future GLIM continuation에서 predictive-equivalent
  - Compose가 boundary live slots와 alpha-renaming만으로 exact
  - long-range re-entry/coreference가 finite-live-width 반례를 만들지 않음
  - TRUE proper parts가 TOKEN/SHUFFLE보다 measured live width와 residual을 감소
```

## 11. 1차 출처

- Orbanz, Roy, *Bayesian Models of Graphs, Arrays and Other Exchangeable Random Structures*:
  https://arxiv.org/abs/1312.7857
- Crane, Dempsey, *Edge Exchangeable Models for Interaction Networks*:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC6241523/
- Crane, Dempsey, supplement — canonical order-of-appearance selection function:
  https://www.tandfonline.com/doi/suppl/10.1080/01621459.2017.1341413
- Caron, Fox, *Sparse graphs using exchangeable random measures*:
  https://arxiv.org/abs/1401.1137
- Veitch, Roy, *Sampling and Estimation for (Sparse) Exchangeable Graphs*:
  https://arxiv.org/abs/1611.00843
- Crane, Dempsey, *Relational exchangeability*:
  https://arxiv.org/abs/1607.06762

## 12. 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE29_LIFTED_ORBIT_RELATIONAL_STATE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE67_SPARSE_RELATION_GRAPH_QUERY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE69_UNSEEN_EDGE_NO_FREE_LUNCH_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE80_RELATIONAL_COLOR_REFINEMENT_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE128_HBR_BLOCK_RELATION_CANDIDATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE266_FUTURE_CLOSED_RELATIONAL_KEY_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE278_IDENTITY_FREE_SOFT_PARTITION_RECURSIVE_CLOSURE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE279_OVERLAPPING_FEATURE_ALLOCATION_INFORMATION_INTERACTION_BOUND_2026-08-30.md`
