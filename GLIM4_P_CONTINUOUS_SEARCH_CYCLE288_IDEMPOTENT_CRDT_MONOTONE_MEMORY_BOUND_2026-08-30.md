# GLIM4-P 연속탐색 Cycle 288 — idempotent CRDT·monotone memory 경계

작성일: 2026-08-30  
상태: `NEW_IDEMPOTENT_DUPLICATE_COLLAPSE_POSITIVE__UNIQUE_FACT_AND_CAUSAL_METADATA_GROWTH__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL 관문

Cycle287의 resource fragments는 동일 fact가 반복돼도 별개 cell이 될 수 있었다. 이번에는 state-based CRDT의
join-semilattice를 써서 duplicate Write를 idempotent하게 접고, 분산된 state를 순서와 중복 전달에 무관하게 exact merge하는
것이 GLIM 의미장부의 성장률을 바꾸는지 감사한다.

## 1. 문헌의 실제 양성

state-based CRDT의 state가 join-semilattice이고 update가 monotone하며 merge가 least upper bound `join`이면,

```text
x join y = y join x
(x join y) join z = x join (y join z)
x join x = x
```

가 성립한다. eventual delivery 아래 replica는 같은 update 집합을 받은 뒤 같은 state로 수렴한다. idempotence 때문에 같은
delta를 여러 번 받아도 결과가 바뀌지 않는다.

따라서 exact duplicate collapse는 실제 양성이다.

```text
G-Set:
  같은 fact를 10,000번 add해도 unique element 하나만 저장.

G-Counter/frequency map:
  같은 key의 반복 observation을 occurrence row 대신 integer sufficient count로 합산.

delta-CRDT:
  full state 대신 작은 recent delta만 전송하면서 join의 idempotence를 유지.
```

이는 `반복 관측을 매번 저장하지 않고 합성 가능한 통계로 접는다`는 유효한 분산기억 원리다.

## 2. unique fact 하한

중복 제거는 occurrence 수를 unique key 수로 낮추지만 서로 다른 key/value를 합치지 않는다. N개의 independent fact가 모두
future query 대상이면 grow-only set/map state는 N개를 보존해야 한다.

```text
duplicate observations M >> N  -> count/map으로 큰 압축 가능
unique query-distinct facts N   -> Omega(N) payload + address/route
```

semantic equality key를 이미 안다면 중복을 접을 수 있다. 그러나 raw GLIM surface가 다른 두 mention이 같은 entity/fact인지
결정하는 것이 원래 semantic binding 문제다. full literal equality만 쓰면 suffix/count table이고, supplied entity key를 쓰면
binder oracle이다.

## 3. order-sensitive 예측과 join의 충돌

join은 update 순서에 무관하다. 그러나 next-choice prediction은 동일 multiset이라도 순서가 다르면 달라질 수 있다.

```text
history A = x then y
history B = y then x

G-Set(A) = G-Set(B)
but P(next|A) can differ from P(next|B)
```

따라서 plain idempotent set/counter는 exchangeable frequency law만 보존한다. 문맥 순서, recency, overwrite, negation을 살리려면
다음 정보가 추가된다.

```text
- timestamp / Lamport clock
- unique operation dot
- causal context / version vector
- sequence identifier / ordered log
- removal tombstone 또는 그와 동등한 stability metadata
```

이 metadata는 장부가 사라진 것이 아니라 order·deletion 정보를 별도 rail로 보존한 것이다.

## 4. 작은 delta와 작은 total state는 다르다

delta-CRDT는 네트워크로 보낼 update fragment를 작게 만들지만 full replica state의 unique set/map을 지우지 않는다. grow-only
set의 state는 set 크기와 함께 자란다는 것이 문헌에도 명시돼 있다.

operation-based CRDT는 작은 operation message를 쓸 수 있으나 reliable exactly-once/causal delivery 또는 duplicate 억제를 위한
log가 필요하다. 전송량 감소를 total memory 감소로 계산하면 틀리다.

remove를 지원하는 OR-Set도 tombstone을 없앨 수 있지만 unique add identifier와 causal/version metadata가 필요하다. safe
metadata GC는 모든 relevant replica가 removal을 봤다는 stability proof를 요구한다. 이는 Cycle286의 close certificate와 같다.

## 5. GLIM과의 실제 교집합

GLIM4-01/LCC는 이미 같은 context key의 repeated choice를 `(zero_count, one_count)`로 접는다. occurrence마다 row를 두지 않고
unique order64 key마다 count를 남긴다. 이것이 CRDT count-map 양성의 단일-stream 버전이다.

```text
GLIM4-01/LCC에서 확인된 것:
  repeated exact context observation -> count로 합산
  independent segment count maps -> key별 addition으로 Compose
  count=1 dead row -> 조회 불변량으로 exact 제거
  TRUE가 SHUFFLE/TOKEN보다 100M BPC 우위

남은 실패:
  unique context key 수가 corpus와 함께 성장
  100M LCC도 T64 checkpoint보다 약 12배 큼
  T64보다 absolute BPC와 scaling slope가 열세
  exact context equality는 dynamic semantic identity/query가 아님
```

따라서 CRDT식 idempotence는 새 GLIM-P가 아니라 성공한 count-ledger/LCC의 합성 원리를 다시 설명한다.

## 6. State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  GLIM-C legal state + grow-only/causal map from semantic key to value/count
  + order, removal, version metadata.

Write(address,value):
  supplied semantic equality key면 join/add.
  raw exact GLIM suffix key면 count ledger.

Compose(S_A,S_B):
  monotone duplicate-insensitive fact에는 join.
  chronological concatenation에는 cross-order/causal metadata가 추가로 필요.

Read(query,state):
  known key lookup은 exact.
  current raw context가 semantic key를 만드는 law는 없음.

Credit:
  same-key counts의 likelihood update는 가능.
  latent entity equality와 relation type birth는 CRDT가 학습하지 않음.

LegalOutput:
  count/value를 GLIM-C legal choice distribution으로 normalize.
```

## 7. 근본·형식·공학 카드

```text
검증된 성공 원리 A:
  동일 key의 반복 evidence를 합성 가능한 count로 보존하면 occurrence log를 없앨 수 있다.

검증된 성공 원리 B:
  idempotent merge는 duplicate delivery를 결과 변화 없이 제거한다.

사용하는 GLIM 근본 구조:
  exact choice event와 legal output; forced path는 compiler가 제거 가능.

형식 계약:
  monotone fact/count join은 exact.
  arbitrary temporal prediction, overwrite, negation, deletion은 join만으로 닫히지 않음.

공학 경로:
  repeated identical events가 많으면 count/map이 occurrence log보다 작음.
  total unique keys, count bits, timestamps, dots, tombstones, version vectors를 모두 계산해야 함.

generic 부분:
  semilattice, CRDT, count map, causal metadata.

GLIM 고유분:
  기존 LCC에서 측정된 canonical choice-code 품질 신호뿐이며 새 semantic state는 없음.

미확인:
  canonical GLIM이 semantic equality key를 자생시키거나 controls보다 unique semantic fact 수를 줄인다.
```

## 8. 과거 실패 환원

```text
exact literal-key count map       -> GLIM4-01/LCC/CTW table
unordered grow-only fact set      -> relational exchangeability / Cycle280
semantic entity key               -> supplied binder / Cycle40·281
unique operation dots             -> occurrence/endpoint ledger
tombstone·causal stability        -> close certificate / Cycle174·286
ordered sequence CRDT             -> content-addressed ordered log / Cycle37·43
```

## 9. 판정

```text
맞음:
  idempotent join은 duplicate facts/deltas를 exact하게 접고 replica Compose를 안정시킨다.
  repeated exact-key observations는 occurrence log 대신 count로 보존할 수 있다.

틀림:
  delta message가 작으면 total state도 작다.
  join-semilattice가 unique facts, causal order, deletion metadata를 자동으로 없앤다.
  unordered frequency state가 general next-choice sequence prediction에 충분하다.

미확인:
  raw GLIM proper-part가 surface가 다른 mention 사이 semantic equality key를 controls보다 정확히 낳는다.
```

최종 판정은

`NEW_IDEMPOTENT_CRDT_MEMORY_BOUND__STATE_BASED_CRDTS_USE_COMMUTATIVE_ASSOCIATIVE_IDEMPOTENT_JOIN_TO_MERGE_MONOTONE_REPLICA_STATE_AND_EXACTLY_COLLAPSE_DUPLICATE_UPDATES__REPEATED_OBSERVATIONS_OF_THE_SAME_KNOWN_KEY_CAN_BE_REDUCED_FROM_AN_OCCURRENCE_LOG_TO_A_COUNT_OR_UNIQUE_SET_ENTRY__THIS_IS_A_REAL_DISTRIBUTED_MEMORY_POSITIVE__BUT_N_QUERY_DISTINCT_UNIQUE_FACTS_STILL_REQUIRE_OMEGA_N_PAYLOAD_ADDRESS_AND_ROUTE__PLAIN_JOIN_FORGETS_TEMPORAL_ORDER_AND_CANNOT_DISTINGUISH_PERMUTED_HISTORIES_WITH_DIFFERENT_NEXT_DISTRIBUTIONS__SEQUENCE_UPDATE_AND_DELETE_SEMANTICS_REQUIRE_UNIQUE_DOTS_TIMESTAMPS_CAUSAL_CONTEXT_VERSION_VECTORS_TOMBSTONES_OR_AN_EQUIVALENT_ORDERED_LOG__DELTA_CRDTS_REDUCE_MESSAGE_SIZE_NOT_FULL_REPLICA_STATE__RAW_GLIM_LITERAL_EQUALITY_REDUCES_TO_EXISTING_COUNT_LEDGER_WHILE_SEMANTIC_EQUALITY_REQUIRES_THE_MISSING_BINDER__GLIM4_01_LCC_ALREADY_INSTANTIATES_THE_VALID_COUNT_COMPOSITION_AND_REMAINS_LARGER_AND_WEAKER_THAN_T64__NO_NEW_GLIM_OWNED_PREDICTIVE_STATE_INVARIANT__NO_READY_CANDIDATE`

이다. 코드·학습·CPU/GPU는 실행하지 않는다.

## 10. 다음 비동형 관문

CRDT count가 반복 history를 작게 만드는 이유는 known source family에서 count가 sufficient statistic이기 때문이다. 다음에는
**고정차원 additive sufficient statistic의 존재조건**을 Pitman-Koopman-Darmois형 경계와 sequence predictor 관점에서
감사한다.

```text
질문:
  raw GLIM choice history의 모든 future predictive query를
  fixed-dimensional additive statistic T(A++B)=T(A)+T(B)로 보존하는
  nontrivial natural source family가 있는가?

즉시 반복판정:
  iid/exchangeable count only       -> order loss
  context별 count                   -> CTW/LCC growing ledger
  learned finite latent state       -> HMM/WFA/PSR
  continuous hidden sufficient state -> generic RNN/SSM/vector
```

local 문서에는 Pitman-Koopman-Darmois 정리를 직접 감사한 Cycle이 없다. theorem의 적용조건과 sequence 반례부터 본다.

## 1차 출처

- Marc Shapiro et al., *Conflict-Free Replicated Data Types* (2011):
  https://perso.lip6.fr/Marc.Shapiro/papers/2011/CRDTs_SSS-2011.pdf
- Paulo Sérgio Almeida, Ali Shoker, Carlos Baquero, *Delta State Replicated Data Types*:
  https://arxiv.org/abs/1603.01529
- Annette Bieniusa et al., *An Optimized Conflict-free Replicated Set*:
  https://arxiv.org/abs/1210.3368
- Mukund, Shenoy, Suresh, *Optimized OR-Sets Without Ordering Constraints*:
  https://www.cmi.ac.in/~madhavan/papers/mss-tr-2013.php

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_01_최종판정.md`
- `GLIM4_LCC_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_EFFICIENCY_GOAL_COMPLETION_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE37_COMPRESSED_HISTORY_INDEX_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE43_PARTIALLY_COMMUTATIVE_EVENT_STATE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE174_EXACT_ONLINE_ERASURE_EQUIVALENCE_AND_APPROXIMATE_RETENTION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE280_RELATIONAL_EXCHANGEABILITY_ENDPOINT_INCIDENCE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE287_SEPARATION_RESOURCE_ALGEBRA_DISTRIBUTED_MEMORY_BOUND_2026-08-30.md`
