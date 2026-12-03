# GLIM4-P 연속탐색 Cycle 266 — future-closed relational key 경계

## 0. 잠금

- 기본 GOAL은 바꾸지 않는다: GLIM 문자→비트 직접 치환과 합법 실행/조립이 vector preprocessing에서 소실되지 않는 general predictor를 찾는다.
- `State / Write / Compose / Read / Credit / LegalOutput`을 모두 닫기 전에는 후보가 아니다.
- matched `TRUE / SHUFFLE / TOKEN`과 총 저장량·탐색량을 함께 비교한다.
- sealed failure인 exact literal/position ID, parser·semantic graph 선공급, growing ledger, predictive quotient, RAPI 무제한 탐색을 재실행하지 않는다.
- 이번 Cycle은 정리·문헌 감사다. 코드, 학습, CPU/GPU 실험은 0회다.

## 1. 질문

Cycle264의 relational description은 현재 graph에서 singleton일 때만 node를 가리켰고, Cycle265의
canonization은 whole graph의 동형 key이지 occurrence의 영구 주소가 아니었다. 그렇다면 관측 표본의 우연한
singleton이 아니라, 허용되는 모든 미래 world에서 duplicate를 금지하는 schema-level relational key를 쓰면
vector 없는 영구 주소를 만들 수 있는가?

## 2. 문헌에서 확인된 양성

관계형 key와 functional dependency(FD)는 단순한 현재 singleton보다 강하다. 허용 world 전체에 대해

`K(e1) = K(e2) => e1 = e2`

가 불변식으로 공급·강제되고 source와 query가 같은 `K`를 만들 수 있다면, `K`는 dense vector 없이도
extension-stable direct address다. DB는 같은 key의 잘못된 삽입을 거절하거나 동일 entity update로 처리할 수 있다.

Graph key는 한 attribute만이 아니라 topology와 value property를 재귀적으로 묶을 수 있다. 예를 들어 대학을
`이름+도시`, 도시를 `이름+국가`로 식별하는 식이다. 따라서 **typed relational graph와 참인 key law가 이미
있다면**, 복합 관계만으로 node를 vector 없이 찾아가는 것은 공학적으로 말이 된다. 이것이 이번 Cycle의 실제 양성이다.

## 3. finite-prefix에서 future law를 얻을 수 없다는 정리

유한 관측 DB/graph `D`에서 후보 `K`가 모두 유일하다고 하자. 미래 extension이 제한되지 않았다면, 기존 entity의
`K`를 그대로 복사하면서 identity 또는 나머지 값은 다른 새 entity를 하나 추가한 `D'`를 항상 만들 수 있다.

`D |= Unique(K)` 이더라도 `모든 D' ⊇ D에 대해 D' |= Unique(K)`는 따라오지 않는다.

따라서 유한 말뭉치의 empirical uniqueness는 future-closed key의 논리적 증명이 아니다. 미래 안정성은 다음 중
하나에서만 온다.

1. 외부에서 공급되고 write 시 강제되는 schema integrity constraint
2. duplicate를 생성하지 않는다고 알려진 domain/generator law
3. immutable unique ID
4. 충돌을 허용하는 확률적·근사 key와 exception/candidate 관리

1~3은 supplied law/ID이고, 4는 exact address가 아니며 충돌 장부가 필요하다. TANE과 CFD/key-discovery가 찾는 것은
현재 structured instance에서 성립하거나 exception이 적은 가설이다. 문헌도 그것을 domain fact로 자동 승격하지
않으며 analyst/domain validation 또는 constraint enforcement를 요구한다.

## 4. graph key가 시작하는 지점과 raw GLIM의 지점

graph-key 알고리즘의 입력에는 이미 typed/labeled node, directed labeled edge, attribute/value, 그리고 match를
비교할 entity/node identity가 있다. recursive pattern과 subgraph matching은 이 구조 위에서 key를 채굴한다.
즉 raw text occurrence에서 semantic node·relation·property role·entity identity를 발명하는 알고리즘이 아니다.

raw GLIM이 직접 주는 것은 exact character/choice occurrence, order/boundary, C/J/T provenance, legal state다.
후보 key를 raw GLIM으로 내리면 다음처럼 기존 경계로 환원된다.

- literal name/span key: exact content identity/cache
- position/birth-order key: supplied position ID
- finite C/J/T feature conjunction: collision/automorphism; 기존 작은 morphology signal
- `이름+도시+국가` 같은 semantic composite: parser, entity linking, typed relation graph가 먼저 필요
- next-loss로 key와 grounding을 함께 발견: predictive quotient 또는 RAPI/program induction search

따라서 recursive graph key의 양성은 보존하지만, 그것이 raw GLIM proper-part에서 자생했다는 증거는 없다.

## 5. 후보 기계 GFKR의 6요소 감사

가칭 `GFKR = GLIM Future-Key Router`를 가장 강하게 세우면 다음과 같다.

### State

GLIM-C legal state, key schema `Σ`, semantic tuple/graph ledger `G`, `key→entity/value` index,
collision/exception rows. Key schema는 작을 수 있지만 index와 values는 entity 수에 따라 증가한다.

### Write

현재 raw span을 entity attribute/relation으로 parse·ground하고 composite `K`를 계산한다. 참인 schema가 같은 K는
같은 entity라고 보장하면 merge/update한다. 그러나 raw GLIM에는 grounding과 schema가 없고 empirical K는 미래에
충돌할 수 있다.

### Compose

`Σ`가 참이고 global grounding이 공급되면 disjoint key map union과 equal-key merge가 exact다. 하지만 segment A의
`Alex+Seoul→x`와 segment B의 `Alex+Seoul→y`가 같은 사람인지 동명이인인지 segment state만으로 결정되지 않는다.
merge는 오합일 수 있고, 둘을 유지하면 key 위반, 하나를 버리면 정보 손실, conflict set 보존은 growing ledger다.

그러므로 segment별 uniqueness 두 개는 union uniqueness를 보장하지 않는다. exact Compose에는 segment 밖의 global
key law/identity correspondence가 필요하다.

### Read

query가 key field 전부를 같은 semantic schema로 ground하면 direct lookup이 된다. field가 빠지거나 query가 다른
표현을 쓰면 recursive resolution, candidate list 또는 scan이 필요하다. raw query bit 자체는 semantic K를 주지 않는다.

### Credit

next-choice loss는 현재 예측효용과 FD exception을 점수화할 수 있다. 그러나 미래 모든 extension에서의 integrity나,
관측상 동일한 두 parse 가운데 실제 entity identity를 증명하지 못한다. schema·grounding 동시 탐색은 다시
RAPI/program induction의 feasibility 문제로 돌아간다.

### LegalOutput

lookup 뒤 출력은 GLIM-C의 exact legal normalization으로 만들 수 있다. 조건부 통과다.

### 최종 상태

`Write`, `Read`, `Credit`이 raw GLIM proper-part로 닫히지 않았다. `Compose`도 supplied global law 없이는 닫히지 않는다.
따라서 READY가 아니다.

## 6. 저장량과 탐색 공학

- key **schema**는 O(1) 또는 작을 수 있으나 n개의 서로 다른 entity/value를 exact read하려면 적어도 n개의 index/value
  entry가 필요하다. learned parameter를 크게 줄일 수는 있어도 total memory가 bounded-state가 되는 것은 아니다.
- 이것은 장부 분기를 무효화하지 않는다. 사용자 목표상 `큰 외장 기억 + 작은 학습 파라미터`는 유효한 공학 후보다.
  다만 parameter만 세고 graph/index 저장량을 빼면 안 된다.
- candidate key의 작은 크기 존재 판정은 일반적으로 NP-complete이고, FD discovery는 attribute 수에 exponential한
  경우와 exponential output을 가진다. graph-key mining도 k-bound/support/pruning이 필요한 탐색이다.
- graph-key entity matching 자체도 일반적으로 난해하다. 따라서 semantic graph를 공급해도 작은 고정 연산이
  자동으로 따라오지 않는다.

## 7. 성공 원리와 GLIM 소유권 gate

이전 성공들의 공통 원리는 `정보가 실제로 관측됨`, `손실까지 짧은 credit path`, `병렬 구현 가능`, `baseline이
못 쓰는 고유 신호`였다. 참인 relational key는 앞의 세 조건을 구조화된 DB 안에서는 만족할 수 있다. 그러나 현재
GLIM에서는 semantic key field와 entity relation이 관측되지 않고, key discovery search가 길며, decoded value 위의
동일 key/index는 TOKEN과 SHUFFLE도 사용할 수 있다.

matched 비교는 세 arm에 같은 extracted graph, key schema, index/exception budget, mining/search budget을 줘야 한다.
supplied graph/key로 모두 성공한다면 그것은 DB key의 성과이지 GLIM bit 소유권이 아니다. TRUE 소유권은 C/J/T의
정준 부분이 high-mass nonlocal relation의 key를 더 짧고 정확하게 ground하여 `TRUE−max(SHUFFLE,TOKEN) ≥ 0.03 BPC`
와 더 낮은 total bits/search를 동시에 보일 때만 인정한다. 현재 확인된 GLIM-owned nonlocal gain은 이 기준에 못 미친다.

## 8. 판정

`NEW_SCHEMA_KEY_BOUND__A_TRUE_ENFORCED_RELATIONAL_KEY_IS_A_VECTORLESS_EXTENSION_STABLE_ADDRESS__FINITE_PREFIX_UNIQUENESS_CANNOT_CERTIFY_FUTURE_UNIQUENESS_BECAUSE_A_DUPLICATE_KEY_EXTENSION_ALWAYS_EXISTS__GRAPH_KEY_DISCOVERY_PRESUPPOSES_TYPED_EDGES_ATTRIBUTES_AND_ENTITY_IDS__RAW_GLIM_DOES_NOT_GROUND_OR_REGENERATE_THE_COMPOSITE_KEY__NO_READY_CANDIDATE`

- 맞음: 참으로 강제되는 schema key는 vector 없는 영구 주소다.
- 틀림: 유한 말뭉치에서 현재 유일한 composite가 미래에도 key라고 증명된다는 주장.
- 미확인: raw GLIM C/J/T가 semantic key schema와 양쪽 grounding을 matched control보다 유의미하게 더 싸게 만드는가.
- 실행 판정: `NO_READY_CANDIDATE`; 코드/학습/CPU/GPU 0회.

## 9. 다음 비동형 조건 — keyed join navigation

key는 node를 식별하지만 natural query가 target key 전체를 반복한다는 보장은 없다. 다음에는 query가 가진 anchor key에서
functional foreign-key / inclusion-dependency path를 따라 target으로 가는 `keyed join machine`을 감사한다.

양성조건은 `grounded anchor key + 각 단계 outdegree 1인 참인 join law + query와 state가 공유하는 relation path`다.
이 경우 target key를 query에 다시 쓰지 않아도 vector 없는 deterministic navigation이 가능하다. 핵심 반증 질문은
relation path와 anchor grounding이 raw GLIM proper-part에서 학습·재생되는가, 아니면 supplied schema/parser와 graph
ledger를 다시 부르는가다. 이는 key의 uniqueness 문제와 달리 **주소 간 방향성·합성 경로**를 다루므로 다음
비동형 frontier로 잠근다.

## 10. 근거

### 1차 문헌

- Alipourlangouri & Chiang, *Discovery of Keys for Graphs [Extended Version]*: https://arxiv.org/abs/2205.15547
- Fan et al., *Keys for Graphs*: https://www.vldb.org/pvldb/vol8/p1590-fan.pdf
- Huhtala et al., *TANE: An Efficient Algorithm for Discovering Functional and Approximate Dependencies*: https://www.cs.helsinki.fi/u/htoivone/pubs/tane_99.pdf
- Lucchesi & Osborn, *Candidate keys for relations*: https://www.sciencedirect.com/science/article/pii/0022000078900090
- Mannila & Räihä, *On the complexity of inferring functional dependencies*: https://www.sciencedirect.com/science/article/pii/0166218X92900315
- Chiang & Miller, *Discovering Data Quality Rules*: https://www.vldb.org/pvldb/vol1/1453980.pdf

### 내부 잠금

- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE264_RELATIONAL_DESCRIPTION_OPEN_WORLD_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE265_EXTENSION_CONSISTENT_CANONICAL_ADDRESS_IMPOSSIBILITY_2026-08-30.md`

