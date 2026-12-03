# GLIM4-P 연속탐색 Cycle 281 — session 폭의 조건부 양성과 last-occurrence·INDEX 하한

작성일: 2026-08-30  
상태: `NEW_FINITE_LIVE_WIDTH_CONDITIONAL_POSITIVE__LAST_OCCURRENCE_ORACLE_AND_INDEX_BOUND__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. 사용자 지시·GOAL 잠금

```text
목표:
  GLIM 문자→비트와 합법 실행·조립을 보존하면서 동적 의미관계를 학습·보존·선택 읽는
  GLIM 고유 일반 예측기관을 도출한다.

반드시 지킬 것:
  State/Write/Compose/Read/Credit/LegalOutput, TRUE/SHUFFLE/TOKEN,
  과거 실패 비반복, total state·route·ledger 비용, GLIM 근본·형식·공학 경계.

하면 안 되는 것:
  K-register 수만 바꾼 재시험, supplied semantic binder/parser, vector entity memory,
  heuristic eviction을 exact 기억대수로 승격, 코드·학습·CPU/GPU 실행.

이번 허가 범위:
  session automata·pathwidth·streaming coreference 문헌과 정보하한의 이론 감사.
```

```text
활성 GOAL 원문:
  문자-비트 직접 치환과 합법 실행·조립이 vector 전처리로 소실되지 않는
  GLIM 고유 general predictor를 찾는다.

GOAL의 현재 미해결 병목:
  arbitrary entity/endpoint를 영구 장부 없이 source에서 later query까지 보존하는 법.

후보가 병목을 바꾸는 직접 메커니즘:
  전체 entity가 아니라 미래 edge를 아직 가진 boundary-live endpoint만 register에 남긴다.

직접 측정값:
  maximum live width, forgotten endpoint 재등장률·regret, state/route bytes,
  exact Compose, nonlocal affected mass, TRUE-SHUFFLE/TOKEN BPC.

성공 시 달라지는 것:
  relation 수가 늘어도 상태는 semantic frontier width에만 의존한다.

범위 우회 방지:
  coreference 응용 F1이 아니라 raw GLIM next-choice State/Write/Read의 충분성을 판정한다.
```

## 1. Cycle280에서 나온 가설

Cycle280은 exchangeability가 vertex 이름은 지워도 endpoint incidence는 지우지 못함을 보였다. 이번 가설은
incidence 전체를 저장하지 않고 현재 cut를 넘어 미래에 다시 쓰일 endpoint만 `live frontier`로 남기는 것이다.

```text
past relation graph ---- cut ---- future
          |<-- future edge를 가진 endpoint만 live -->|
```

관계의 총수가 `n`이어도 동시에 살아 있는 endpoint 수 `w`가 작다면, `O(w)`개의 exact binding과 finite control로
streaming prediction을 할 가능성이 있다.

## 2. 문헌에서 확인된 실제 양성

### 2.1 k-bounded session automata

session automata는 infinite data alphabet의 각 값이 처음 나타난 위치부터 마지막으로 나타난 위치까지를 하나의
session으로 본다. 모든 위치에서 겹치는 session 수가 최대 `k`인 data word는 `k`-bounded이며, `k`개 register의
fresh/reuse 기호로 symbolic normal form을 만들 수 있다.

이는 중요한 양성이다.

```text
값 종류의 총수 = unbounded
동시 session 수 = k
필요 register 수 = k
```

즉 총 entity 수와 동시 live width를 분리하는 형식언어는 실제로 존재한다.

그러나 이 형식은 입력이 이미 `(finite label, data value)`이고 fresh/reuse equality가 관측되는 data word를 다룬다.
학습도 membership/equivalence query를 쓰는 active learning이다. raw 문자가 entity 값·동일성·마지막 사용을 자생시키는
결과가 아니다.

### 2.2 graph pathwidth/vertex separation

정점 순서의 cut마다 prefix에 있으면서 suffix 정점과 edge를 가진 vertex 수를 separator/frontier라 하자. 이 최대값의
최소화는 graph pathwidth와 동치다. 관계 graph와 endpoint가 이미 주어지고 pathwidth `w`가 작다면, cut를 넘는
boundary vertex만 남기는 동적계획법과 streaming composition이 가능하다.

이것도 진짜 양성이다. 다만 graph와 미래 cross-cut edge가 이미 정해져 있어야 frontier를 안다.

### 2.3 자연어에서의 근사 bounded memory

constant-memory incremental coreference 연구는 entity cluster를 유지하다가 멀고 덜 중요한 cluster를 evict한다.
OntoNotes 실험에서는 singleton을 600 token, 다른 cluster를 1200 token 기준으로 버렸고 F1 손실이 작았다.
streaming cross-document coreference도 추적 mention 수를 제한했을 때 성능 영향이 작다는 결과를 보고했다.

이는 **분포상 근사 eviction이 실용적일 수 있다**는 양성이다. 하지만 두 계열은 mention/span encoder, pair scorer,
cluster representation을 쓰고 task supervision을 받는다. 버린 entity는 다시 읽지 않으며 exact inverse Read를
보장하지 않는다.

## 3. 조건부로 완성되는 finite-live relational algebra

source stream이 다음을 직접 준다고 가정한다.

```text
OPEN(e)      새 endpoint e가 미래 relation에 들어옴
USE(e,r,v)   e를 relation r의 endpoint로 사용하고 value v를 갱신
CLOSE(e)     이후 어떤 legal continuation도 e를 다시 참조하지 않음
live_count <= w
```

그러면 다음 대수는 성립한다.

```text
State:
  GLIM-C legal state + finite control + at most w live endpoint bindings + relation summary.

Write(address,value):
  OPEN에서 free slot 할당, USE에서 endpoint/value 갱신, CLOSE에서 slot 해제.

Compose(S_A,S_B):
  A의 right boundary live interface와 B의 left boundary interface를 alpha-renaming해 glue.
  cross-boundary endpoint correspondence가 interface에 모두 포함되면 결합적으로 합성.

Read(query,state):
  query의 endpoint equality가 live slot 하나를 선택하고 그 relation value를 읽음.

Credit:
  OPEN/USE/CLOSE route와 value law의 next-choice loss를 분리 갱신.

LegalOutput:
  GLIM-C legal branch 전체에서 exact normalization.
```

이는 K를 임의로 자른 register cache와 다르다. **참인 online CLOSE law와 bounded overlap**이 있다면 K=`w`가 충분하다는
구조 정리다.

## 4. 새 last-occurrence oracle 경계

문제는 session의 끝이 `last occurrence`로 정의된다는 점이다. 시각 `t`까지 entity `e`가 보였다고 하자. raw prefix가
같은 두 legal continuation를 만들 수 있다.

```text
z0: e가 다시 나타나지 않음
z1: 임의로 긴 gap 뒤 e가 다시 나타나 과거 value를 query
```

현재 prefix만 보는 online learner는 `z0`와 `z1` 중 어느 미래가 올지 구별할 수 없다. 따라서 다음 셋 중 하나가 없는
한 exact `CLOSE(e)`를 발행할 수 없다.

1. source에 명시된 semantic close marker
2. e의 재등장을 문법적으로 금지하는 supplied language law
3. 모든 future suffix에 대한 predictive-equivalence proof

3은 Cycle174의 predictive right congruence다. 1·2는 raw GLIM-C가 주지 않는다. GLIM-C의 글자 codeword 종료는 한글
조립의 종료일 뿐 entity나 담화관계의 종료가 아니다.

즉 session width는 hindsight에서는 계산할 수 있어도 raw autoregressive prefix에서 안전한 register 해제법을 자동으로
주지 않는다. `Last(w)`를 online event로 쓰면 미래 oracle을 숨긴 것이다.

## 5. 새 INDEX 하한 — 나중에 하나만 묻더라도 전부 live다

prefix에 서로 다른 entity `e_1,...,e_k`와 독립 bit value `b_1,...,b_k`를 쓴다. 이후 future query는 임의 index `i`를
선택해 `b_i`를 요구할 수 있다고 하자.

state가 `k` bit보다 작으면 가능한 state 수가 `2^k`보다 작다. 비둘기집 원리에 의해 서로 다른 두 assignment
`b != b'`가 같은 state에 들어간다. 둘이 다른 좌표 `i`를 query하면 같은 state가 두 답을 동시에 낼 수 없다.

따라서 zero-error exact Read에는 최소

```text
bits(State) >= k
```

와 `query i -> entity/value` route가 필요하다. randomized constant-error에서도 one-way INDEX는 `Omega(k)` communication을
요구한다.

중요한 점은 미래가 한 번에 entity 하나만 query해도 하한이 선다는 것이다. `현재 문장에 동시에 등장한 수`가 아니라
**어떤 future query에도 다시 선택될 수 있는 수**가 진짜 live width다. open-world language에서 close proof가 없으면
과거의 모든 query-relevant fact가 live다.

## 6. Compose 반례

segment A가 다음 상태를 만든다.

```text
A: e1->0, e2->1
```

segment B는 surface alias `x`를 다시 언급하고 그 값을 묻는다. `x=e1`인 전체 history와 `x=e2`인 전체 history는
`S(A)`와 B의 local raw form을 같게 만들 수 있지만 정답은 다르다.

exact Compose에는 다음 중 하나가 더 필요하다.

- A/B를 잇는 endpoint identity map
- 두 alignment의 posterior/candidate set
- raw cross-boundary coreference proof
- B가 완전한 key/value를 다시 제공

이 정보가 boundary interface에 없으면 Compose가 깨지고, 있으면 live-interface ledger가 돌아온다. pathwidth 양성도
cross-cut edge/endpoint가 supplied일 때만 적용된다.

## 7. 과거 실패사 환원

| 이번 구성요소 | 가장 가까운 계열 | 같은 불변량/실패 |
|---|---|---|
| k live endpoint registers | Cycle35·46 | bounded equality cache, binder 미관측 |
| fresh/reuse route learning | Cycle247 | teacher 또는 supplied prefix label 필요 |
| semantic CLOSE와 삭제 | Cycle173·174 | exact erasure = predictive right congruence |
| sentence-local expiry | Cycle106 | 장거리 담화관계는 별도 증거 필요 |
| nested live frontier | Cycle220 | stack top Gather만 닫히고 value law 미정 |
| arbitrary endpoint query | Cycle214·250 | point-query value 정보하한 |
| graph boundary state | Cycle280 | endpoint incidence/correspondence 필요 |

따라서 `register K를 small constant로 정한다`, `distance eviction threshold를 튜닝한다`, `sentence boundary에서 모두
close한다`는 구현은 봉인된 반복이다.

이번 Cycle의 새 진전은 다음 두 문장이다.

1. exact bounded-live 양성의 필요충분 인터페이스는 `future-crossing endpoint frontier`이며 graph에서는 pathwidth,
   data word에서는 k-bounded session으로 형식화된다.
2. raw online learner에게 그 frontier의 퇴장을 알려 주는 last-occurrence event는 미래 oracle이고, 임의 재진입을 허용하면
   INDEX 하한 때문에 dormant fact도 live다.

## 8. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  주소와 내용을 live endpoint별로 분리하면 superposition 없이 선택 읽기가 가능하다.

검증된 성공원리 B:
  미래에 다시 쓰이지 않는 증거를 exact하게 제거하면 total memory를 줄일 수 있다.

사용하는 GLIM 근본 구조:
  raw occurrence 순서, exact character payload, legal branch normalization.
  semantic OPEN/CLOSE와 entity equality는 제공하지 않는다.

형식 계약:
  supplied k-bounded session과 boundary identity map 아래 Compose/Read는 닫힌다.
  raw GLIM prefix만으로 exact CLOSE와 cross-boundary alignment는 닫히지 않는다.

공학 경로:
  실제 live width가 작으면 O(w) memory와 direct slot Read가 가능하다.
  heuristic eviction은 generic cache이며 miss/regret·spill store를 포함해 측정해야 한다.

generic 부분:
  session/register automata, graph pathwidth, cluster eviction, INDEX lower bound.

GLIM 고유분:
  GLIM proper-part가 semantic lifetime·endpoint route를 controls보다 줄이는 증거.
  현재 그런 자연 증거는 없다.

미확인:
  canonical GLIM이 future-crossing endpoint frontier를 TOKEN/SHUFFLE보다 작고 정확하게 예측하는가.
```

## 9. matched TRUE/SHUFFLE/TOKEN 관문

만약 새로운 online lifetime evidence가 발견되면 다음만 허용한다.

```text
공통:
  동일 raw occurrence, live slots, eviction/spill budget, route learner,
  candidate alignment, parameter, training, total bytes, latency.

TRUE:
  canonical proper-part/legal execution으로 OPEN/REUSE/CLOSE proposal.

SHUFFLE:
  code length·빈도·hierarchy/group-size multiset이 같은 permuted parts.

TOKEN:
  동일 surface occurrence identity와 동일 lifetime learner.

필수 성공:
  future-crossing endpoint recall >= 99.9%
  far affected legal-choice mass >= 5%
  TRUE local/body gain >= 0.05 BPC
  TRUE - max(SHUFFLE,TOKEN) >= 0.03 BPC
  slots+spill+miss+route 총 prequential bits 감소
  CLOSE-permute/query-remove/value-permute 절제가 예상대로 붕괴
```

현재는 OPEN/REUSE/CLOSE natural label 자체가 없으므로 train-only oracle도 열지 않는다.

## 10. 최종 판정

```text
State       = SUPPLIED K-BOUNDED SESSION PASS / RAW FUTURE-LIVE SET UNBOUNDED
Write       = LABELED FRESH-REUSE-CLOSE PASS / RAW ENTITY LIFETIME BIRTH FAIL
Compose     = SUPPLIED BOUNDARY INTERFACE PASS / CROSS-SEGMENT IDENTITY FAIL
Read        = LIVE REGISTER QUERY PASS / EVICTED REENTRY FAIL
Credit      = GENERIC CACHE REGRET PASS / EXACT CLOSE CERTIFICATE FAIL
LegalOutput = PASS_BY_GLIM-C

finite-live-width principle = VALID_CONDITIONAL_POSITIVE
raw online last occurrence = FUTURE ORACLE
arbitrary later point query = OMEGA(K) INDEX INFORMATION
approximate eviction = GENERIC CACHE/RATE-DISTORTION
new GLIM-owned state invariant = NONE
READY_FOR_APPROVAL = NO
```

판정문:

```text
NEW_FINITE_LIVE_WIDTH_LAST_OCCURRENCE_AND_INDEX_BOUND__K_BOUNDED_SESSION_AUTOMATA_SHOW_THAT_AN_UNBOUNDED_TOTAL_DATA_INVENTORY_CAN_BE_PROCESSED_WITH_K_REGISTERS_WHEN_AT_MOST_K_FIRST_TO_LAST_OCCURRENCE_INTERVALS_OVERLAP__GRAPH_VERTEX_SEPARATION_EQUALS_PATHWIDTH_AND_FORMALIZES_THE_MINIMUM_FUTURE_CROSSING_ENDPOINT_FRONTIER__THESE_ARE_VALID_CONDITIONAL_STREAMING_POSITIVES__BUT_LAST_OCCURRENCE_IS_DEFINED_BY_THE_UNSEEN_FUTURE_AND_RAW_GLIM_PREFIXES_SUPPLY_NEITHER_SEMANTIC_CLOSE_EVENTS_NOR_ENTITY_EQUALITY__WITHOUT_A_CLOSE_CERTIFICATE_ANY_PAST_ENTITY_CAN_REENTER_AFTER_AN_ARBITRARILY_LONG_GAP__K_INDEPENDENT_ENTITY_VALUES_WITH_A_LATER_ARBITRARY_SINGLE_ENTITY_QUERY_REDUCE_TO_ONE_WAY_INDEX_AND_REQUIRE_OMEGA_K_STATE_BITS_PLUS_ROUTE__EXACT_SEGMENT_COMPOSE_REQUIRES_THE_CROSS_BOUNDARY_ENDPOINT_IDENTITY_MAP_OR_ALIGNMENT_POSTERIOR__HEURISTIC_DISTANCE_EVICTION_IS_AN_APPROXIMATE_GENERIC_CACHE_USING_VECTOR_MENTION_CLUSTER_SCORERS_IN_THE_POSITIVE_LITERATURE__THE_CANDIDATE_REPEATS_REGISTER_AND_PREDICTIVE_ERASURE_FAMILIES__NO_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE
```

상태는
`NEW_FINITE_LIVE_WIDTH_CONDITIONAL_POSITIVE__LAST_OCCURRENCE_ORACLE_AND_INDEX_BOUND__NO_READY_CANDIDATE`다.
코드·학습·CPU/GPU를 실행하지 않는다.

## 11. 다음에 필요한 비동형 조건

임의 독립 relation value와 point query를 유지하면 INDEX 하한을 피할 수 없다. 다음 증거원은 기억매질이나 eviction이
아니라 **future query가 요구하는 relation value들이 작은 shared law 아래 독립이 아님을 관측 가능하게 증명하는 구조**여야
한다.

과거 finite-field syndrome·factorization·version-space를 반복하지 않도록, 다음 감사는 새 알고리즘 이름보다 아래
조건을 먼저 찾는다.

```text
필요조건:
  raw GLIM occurrence에서 직접 관측되는 local constraint가
  k개의 persistent value 자유도를 rank r << k로 실제 감소시키고,
  segment별 constraint basis가 boundary identity 없이 Compose되며,
  later point query가 ledger 없이 unique value를 decode한다.

즉시 반복판정:
  supplied schema/parity -> Cycle4/266/267
  latent low-rank/vector -> tensor/matrix family
  exception rows -> learner+ledger family
  future-equivalence merge -> Cycle16/174
```

이 조건을 만족하는 자연 구조가 없으면 다음 묶음도 `NO_NEW_HYPOTHESIS`로 닫는다.

## 12. 1차 출처

- Bollig et al., *A Robust Class of Data Languages and an Application to Learning*:
  https://arxiv.org/abs/1411.6646
- Kinnersley, *The vertex separation number of a graph equals its path-width*:
  https://doi.org/10.1016/0020-0190(92)90234-M
- Kremer, Nisan, Ron, *On Randomized One-Round Communication Complexity*:
  https://doi.org/10.1007/s000370050018
- Xia et al., *Incremental Neural Coreference Resolution in Constant Memory*:
  https://aclanthology.org/2020.emnlp-main.695/
- Logan IV et al., *Benchmarking Scalable Methods for Streaming Cross Document Entity Coreference*:
  https://aclanthology.org/2021.acl-long.364/
- Grenander et al., *Sentence-Incremental Neural Coreference Resolution*:
  https://aclanthology.org/2022.emnlp-main.28/

## 13. 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE35_REGISTER_OPERATOR_PARSE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE46_NOMINAL_BINDING_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE106_SCOPE_FREE_CAUSAL_ATTACHMENT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE109_RESCAN_FACTOR_GRAPH_REGISTER_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE173_PENCIL_SYMBOLIC_REDUCTION_AND_DUAL_RAIL_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE174_EXACT_ONLINE_ERASURE_EQUIVALENCE_AND_APPROXIMATE_RETENTION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE220_STACK_ROUTED_VALUE_LEDGER_REAUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE247_REGISTER_ROUTE_ORACLE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE280_RELATIONAL_EXCHANGEABILITY_ENDPOINT_INCIDENCE_BOUND_2026-08-30.md`
