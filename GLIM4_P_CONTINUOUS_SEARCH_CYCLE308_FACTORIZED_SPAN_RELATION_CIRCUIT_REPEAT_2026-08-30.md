# GLIM4-P continuous search — Cycle 308

## 주제

spanner output을 전부 materialize하지 않고 factorized relation circuit·provenance semiring이 shared span factors와
GLIM substructure로 exact query answers를 compact하게 보존하는가.

## 활성 GOAL 카드

```text
GOAL:
  GLIM 문자-비트 직접치환과 합법 실행·조립을 보존하면서 동적 의미·문맥 관계를 학습·보존·선택 읽는다.

후보:
  union/product/join distributivity로 span tuple relation과 proof provenance를 DAG로 공유한다.

즉시 폐쇄 조건:
  supplied schema/query, raw tuple leaves, worst-case linear residual, TOKEN 동형 또는 Cycle83/109 반복.
```

## 문헌상 실제 양성

factorized representation은 Cartesian product over union의 distributivity와 shared subexpressions로 flat query result의
중복을 lossless하게 줄인다. 일부 query/data에서는 flat result보다 exponentially succinct할 수 있고 aggregate나 enumeration도
factorized form 위에서 직접 수행할 수 있다.

- Olteanu·Zavodny, *Factorised Representations of Query Results*:
  https://arxiv.org/abs/1104.0867
- Olteanu·Schleich, *Factorized Databases*:
  https://www.cs.ox.ac.uk/dan.olteanu/papers/os-sigrec16.pdf

spanner relation에도 같은 원리는 적용된다. 동일 source span, argument choice, proof suffix가 여러 tuples에 반복되면
union/product DAG가 shared factor를 한 번만 저장한다. 이는 exact nonvector query-result compression positive다.

## 결정적 경계

1. factorization tree는 relation schema와 query hypergraph를 입력으로 받는다. raw GLIM에서 predicate, argument, entity와 query를 만들지 않는다.
2. factorization은 derived Cartesian/join duplication을 줄이지만 distinct raw occurrence leaves는 작은 생성법칙이 없으면 남는다.
3. succinctness는 data/query structure에 의존한다. 알려진 size/readability bound도 일반 input에서 constant-size를 보장하지 않으며 residual은
   input size의 polynomial 또는 linear 이상으로 남을 수 있다.
4. provenance circuit은 supplied derivations를 공유한다. causal rule/weight를 학습하거나 rare contradictory fact를 지워도 되는지 결정하지 않는다.
5. segment Compose에는 global entity IDs, cross-boundary joins와 base tuple union이 필요하다. circuit merge는 storage compiler이지 semantic law가 아니다.
6. GLIM proper-part가 repeated proof factors와 정렬된다는 evidence가 없고 TOKEN/byte relations에도 동일 factorization이 가능하다.

## 계약 판정

```text
State:
  supplied base span tuples + factorized union/product/join/provenance DAG.

Write:
  base tuple leaf와 annotation을 추가한다. semantic address/value birth는 없다.

Compose:
  relational union/product와 circuit sharing은 가능하지만 cross-boundary IDs와 leaves가 남는다.

Read:
  supplied query restriction, aggregate와 enumeration은 가능하다.

Credit:
  supplied semiring provenance를 전파할 뿐 rule/structure predictive credit는 없다.

LegalOutput:
  GLIM-C가 별도로 담당한다.
```

## 실패사 환원

Cycle83은 이미 `factorized proof는 파생 중복만 줄이고 고유 raw occurrence leaf는 남는다`고 판정했다.
Cycle109 후보 B도 동일한 factorized occurrence/proof DAG를
`REJECT_FACTOR_GRAPH__COMPRESSION_NOT_GROUNDING`으로 봉인했다.

Cycle307의 span tuple을 input으로 바꿔도 state invariant는 같다. 그러므로 새 후보가 아니라 명백한 반복이다.

## 최종 판정

`BLOCKED_REPEAT__FACTORIZED_SPAN_RELATION_CIRCUIT_IS_QUERY_RESULT_AND_PROVENANCE_COMPRESSION__UNION_PRODUCT_DISTRIBUTIVITY_AND_SHARED_SUBEXPRESSIONS_CAN_LOSSLESSLY_REDUCE_REDUNDANT_FLAT_JOIN_OR_SPANNER_OUTPUTS_AND_SUPPORT_DIRECT_AGGREGATION_OR_ENUMERATION__THIS_IS_A_REAL_NONVECTOR_STORAGE_AND_QUERY_EXECUTION_POSITIVE__THE_RELATION_SCHEMA_QUERY_HYPERGRAPH_BASE_SPAN_TUPLES_AND_DERIVATIONS_ARE_INPUTS_AND_FACTORIZATION_DOES_NOT_CREATE_PREDICATES_ARGUMENT_IDENTITIES_GROUNDINGS_OR_CURRENT_SEMANTIC_QUERIES__DISTINCT_RAW_OCCURRENCE_LEAVES_REMAIN_UNLESS_A_SEPARATE_SMALL_GENERATIVE_LAW_EXISTS_AND_WORST_CASE_FACTOR_SIZE_OR_READABILITY_STILL_GROWS_WITH_DATA__PROVENANCE_SHARING_DOES_NOT_LEARN_CAUSAL_RULES_WEIGHTS_OR_PREDICTIVE_CREDIT__SEGMENT_MERGE_REQUIRES_BASE_TUPLE_UNION_GLOBAL_IDENTITIES_AND_CROSS_BOUNDARY_JOINS_SO_CIRCUIT_COMPOSE_IS_A_STORAGE_COMPILER_NOT_A_FIXED_SEMANTIC_LAW__TOKEN_AND_BYTE_RELATIONS_HAVE_THE_SAME_FACTORIZATION__CYCLE83_AND_CYCLE109_ALREADY_SEALED_THE_IDENTICAL_FACTOR_GRAPH_INVARIANT__NO_NEW_GLIM_OWNED_MECHANISM__NO_READY_CANDIDATE`

상태는 `BLOCKED_REPEAT__CYCLE83_109_FACTOR_GRAPH__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 309

Event Calculus·temporal fluent state를 감사한다. 모든 time point나 mention을 저장하지 않고 relation의 initiation·termination과
inertia만 저장해 현재 semantic state를 exact하게 읽는다면 `O(time)` 장부를 `O(changes)`로 줄일 수 있다. supplied event/predicate
recognizer, arbitrary change ledger, retroactive correction, cross-source contradiction, TOKEN 동형 또는 query/identity birth 부재면 닫는다.
