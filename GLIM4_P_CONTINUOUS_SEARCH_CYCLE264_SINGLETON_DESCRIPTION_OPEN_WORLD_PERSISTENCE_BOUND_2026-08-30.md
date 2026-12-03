# GLIM4-P 연속 탐색 Cycle 264 — 유일 관계설명과 오픈월드 주소 지속성 경계

- 날짜: 2026-08-30
- 단계: 문헌·형식·공학 감사
- 실행: 코드 0, 학습 0, CPU/GPU 0
- 후보명: `GSDR` (`GLIM Structural-Description Router`)

## 잠긴 GOAL

문자를 GLIM bit로 직접 치환하고 GLIM-C의 합법 실행·조립을 보존하면서, vector preprocessing으로
구조가 소실되지 않는 GLIM 고유 general predictor를 찾는다. 동적 의미·문맥 관계를 학습하고,
보존하고, 필요한 관계를 선택해 읽어야 한다.

후보는 다음 여섯 메커니즘을 모두 명시해야 한다.

~~~text
State / Write / Compose / Read / Credit / LegalOutput
~~~

TRUE/SHUFFLE/TOKEN은 같은 parameter·ledger·검색·연산 예산으로 비교한다. 봉인된 실패 계열은 다시
실행하지 않는다. `READY_FOR_APPROVAL` 전에는 코드·학습·GPU를 열지 않는다.

## 이번 질문

인공 ID, exact position, vector similarity 없이 자연 문장의 여러 관계를 조합한 짧은 설명이 과거
occurrence 하나를 유일하게 지칭할 수 있는가. 가능하다면 이 설명을 open-world stream의 영구 주소로
쓸 수 있는가.

## 1차 문헌에서 확인한 양성

Krahmer, van Erk, Verleg의 graph-based referring-expression 모델은 장면을 labeled directed graph `G`로
놓고, 대상 root를 가진 작은 설명 graph `H`가 `G`에 어떻게 embedding되는지로 지시 표현을 정의한다.
`H`의 root가 `u`에 embedding되고 다른 어느 node에도 embedding되지 않으면 `H`는 `u`를 유일하게
지칭한다. 고유명 없이도 `탁자 위 그릇 안의 컵` 같은 관계 조합이 주소가 될 수 있다.

Croitoru와 van Deemter의 conceptual-graph 방식도 같은 양성을 보인다. 다만 입력은 이미 주어진 fact KB와
지정된 target object다. 알고리즘은 target에는 참이고 모든 distractor에는 거짓인 fact 조합을 찾는다.
distinguishing description의 존재는 보장되지 않으며 shortest description 문제는 NP-complete다.

Dale과 Reiter 계열 incremental GRE도 입력으로 target `T`와 distractor set `D`를 먼저 받는다. 즉 문헌의
양성은 `관계 graph·target·후보 object가 이미 존재한다`는 조건부 양성이다.

## singleton rooted-embedding 원리

관측 relation graph를 `G`, query description graph를 `H`, query root를 `r`라 하자.

~~~text
Emb_G(H) = { u in V(G) : H embeds in G with r mapped to u }
~~~

그러면 다음은 직접 성립한다.

~~~text
|Emb_G(H)| = 1
  => H is a vectorless discrete selective address in the supplied graph G.
~~~

이는 embedding vector나 attention weight가 없어도 된다. canonical `H`를 key로 색인하면 singleton node의
value row를 직접 읽을 수 있다. 이번 감사에서 보존할 진짜 성공 원리는 이것이다.

## automorphism 불가능성

관측 label과 anchor를 모두 보존하는 graph automorphism `pi`가 `u`를 `v`로 옮긴다면, graph
isomorphism에 불변인 모든 구조 설명은 `u`와 `v`에서 같은 진릿값을 가진다.

~~~text
pi(u) = v, u != v
  => no invariant structural description uniquely selects u over v.
~~~

따라서 같은 automorphism orbit의 occurrence는 관계 설명만으로 구별할 수 없다. finite graph에서 한 node가
모든 automorphism에 고정되어 있으면 전체 graph를 열거하는 식으로 원칙상 정의할 수 있지만, 설명 길이가
`O(|G|)`까지 커질 수 있다. 존재 가능성과 짧고 효율적인 주소는 다르다.

## 새 결정타 — 유일성은 open-world에서 prefix-monotone하지 않다

prefix `A`에 빨간 컵 `u`가 하나만 있다고 하자.

~~~text
G_A:
  red(u), cup(u)

H = "red cup"
Emb_GA(H) = {u}
~~~

이때 `H`는 유일 주소다. 이후 segment `B`가 같은 성질의 새 컵 `v`를 추가하면:

~~~text
G_A++B:
  red(u), cup(u), red(v), cup(v)

Emb_GA++B(H) = {u,v}
~~~

과거에 유일했던 `H`가 미래 distractor 하나 때문에 모호해졌다. 따라서 현재 prefix에서의 singleton은
append-only stream의 persistent Write address가 아니다.

안정성을 지키는 선택지는 세 가지뿐이다.

1. 새 distractor가 생길 때 과거 descriptor와 index를 retroactive하게 강화·재명명한다.
2. 처음부터 immutable unique name 또는 absolute position을 붙인다.
3. 유일하지 않은 후보 set/list를 계속 보존한다.

1은 전체 occurrence graph와 affected-description ledger를 다시 검색하는 비용을 낸다. 2는 Cycle263의 supplied
certificate/position으로 환원된다. 3은 Cycle225의 growing list route로 환원된다.

## raw GLIM이 실제 관측하는 graph

canonical GLIM stream에서 직접 확정되는 것은 다음이다.

~~~text
- character/choice occurrence
- sequence order and character boundary
- C/J/T proper-part provenance
- legal compiler state and forced transition
~~~

`컵`, `탁자`, `그릇`이 semantic object node인지, `위`, `안`이 어떤 object pair의 relation edge인지,
대명사가 어느 occurrence를 가리키는지는 GLIM-C가 직접 관측하지 않는다.

surface literal과 order edge만 쓰면 descriptor는 exact substring, gapped pattern, content landmark 또는 position
ledger로 환원된다. semantic edge를 만들려면 parser/coreference, vector selector, 혹은 RAPI식 predicate/graph
search가 필요하다. 이는 이번 후보 밖의 미해결 메커니즘이다.

total order는 모든 position을 원칙상 구별한다. 그러나 later query가 target position을 운반하지 않으면 읽을
주소가 아니며, `k번째 occurrence`를 함께 주면 supplied pointer다. 이는 semantic reference 발견이 아니다.

## 종이 후보 — GSDR

~~~text
이름:
  GSDR (GLIM Structural-Description Router)

State:
  GLIM-C legal state
  + occurrence/relation graph G
  + canonical descriptor index
  + descriptor-to-value ledger.

Write(address,value):
  새 occurrence u에 대해 |Emb_G(H)|=1인 canonical H를 찾으면 H 아래 value를 쓴다.
  raw GLIM은 semantic G를 공급하지 않는다.
  미래 extension이 H의 singleton을 깨므로 immutable Write key가 아니다.

Compose(S_A,S_B):
  surface/order graph는 offset을 더해 합성할 수 있다.
  B와 A 사이 semantic relation edge는 raw boundary만으로 알 수 없다.
  B가 A의 descriptor와 같은 새 node를 만들면 A의 과거 index를 전역 재평가·재명명해야 한다.

Read(query,state):
  query가 H_q로 이미 parse되고 |Emb_G(H_q)|=1이면 direct indexed Read가 가능하다.
  raw query에서 H_q와 semantic grounding을 생성하는 기관은 없다.
  embedding이 둘 이상이면 scan/list/selector가 다시 필요하다.

Credit:
  supplied graph에서 description cost와 next-choice loss를 결합할 수 있다.
  그러나 자연 NLL만으로 predicate, edge grounding, target occurrence를 zero-error 감독하지 않는다.
  이를 탐색하면 Cycle84~86 RAPI predicate search로 돌아간다.

LegalOutput:
  Read가 성공한 뒤 GLIM-C exact normalization은 가능하다.
  relation graph와 descriptor side ledger는 canonical GLIM program 자체가 아니다.
~~~

## Compose 반례

`S_A`가 descriptor `H`를 row `u`의 key로 저장했다고 하자. `S_B`에 독립 node `v`가 있고, 합성 뒤 `H`가
`v`에도 match된다. `Compose(S_A,S_B)`는 단순 union으로 끝나지 않는다. `H`를 사용하는 모든 과거 posting을
찾아 새 descriptor로 바꿔야 한다. 새 distinguishing relation이 없다면 재명명 자체도 불가능하다.

~~~text
singleton(G_A,H) and singleton(G_B,H)
  does not imply singleton(G_A union G_B,H)
~~~

따라서 static uniqueness는 compositional persistent address law가 아니다.

## 계산비용

supplied graph 조건에서도 general subgraph isomorphism은 NP-complete다. descriptor 크기를 상수 `K`로 제한하면
대략 `O(n^K)` 탐색이 가능하지만, `K`보다 많은 속성이 필요한 target을 놓쳐 completeness가 깨진다.

full graph를 descriptor로 쓰면 uniqueness를 얻는 경우가 늘지만 graph/descriptor/ledger가 함께 커진다.
parameter 수를 작게 유지해도 external state·search·index 비용은 사라지지 않는다.

## 과거 실패사와의 비중복 감사

| 가까운 계열 | 같은 부분 | 이번 새 경계 | 판정 |
|---|---|---|---|
| Cycle84~86 RAPI | predicate certificate로 direct Read | predicate search를 실행하지 않고 supplied graph의 singleton 조건부터 분리 | 조건정리만 보존 |
| Cycle37/40/51 | literal/position/content landmark | semantic graph가 없으면 descriptor가 이 계열로 환원 | 반복 실행 금지 |
| Cycle209 knowledge graph | graph+ledger lookup | supplied object/relation graph에서는 실제 양성 | graph birth는 미해결 |
| Cycle217 two-sided anchor | source/query same key 필요 | singleton H가 양쪽에서 재생성돼야 함 | query parse 미해결 |
| Cycle225 list route | non-singleton candidate set | 미래 extension이 singleton을 list로 되돌림 | persistent key 실패 |
| Cycle227 natural identity | exact copy/finite feature/parse 삼분법 | 관계 conjunction도 parse가 없으면 surface pattern | identity birth 실패 |
| Cycle263 sync/tree code | immutable supplied label | stable descriptor를 만들기 위해 ID를 붙이면 certificate로 환원 | 공짜 안정성 없음 |

GSDR은 임의 predicate 합성을 재시도한 새 알고리즘이 아니다. `이미 관측된 graph에서 언제 관계 설명이
주소가 되는가`와 `그 주소가 append-only extension에서 왜 깨지는가`를 분리한 형식 감사다.

## 근본·형식·공학 카드

~~~text
근본 구조:
  GLIM character-to-bit direct code, prefix-free legal execution, C/J/T provenance를 보존한다.
  이것은 surface form과 boundary를 정확히 주지만 semantic object graph를 자동으로 주지 않는다.

형식:
  direct Read의 충분조건은 rooted embedding set singleton이다.
  automorphism orbit 안의 node는 invariant description으로 구별 불가능하다.
  singleton은 graph extension에 대해 monotone하지 않다.

공학:
  relation extraction, canonical descriptor index, subgraph matching, retroactive reindex 비용을 모두 센다.
  parameter 밖 graph/ledger를 공짜 기억으로 세지 않는다.

generic 부분:
  referring-expression generation, subgraph matching, knowledge graph index.

GLIM 고유 가능분:
  C/J/T proper-part가 자연 semantic graph의 high-mass edge를 더 짧고 안정적으로 제공하는 경우.
  현재 이를 입증한 데이터는 없다.
~~~

## matched TRUE/SHUFFLE/TOKEN gate

세 arm에 같은 node·edge·descriptor·index·ledger·search budget을 준다. literal/order relation도 모두에게 준다.

~~~text
TRUE ownership 필요조건:
  canonical C/J/T proper-part가 high-mass nonlocal relation에서
  1. 더 짧은 singleton descriptor를 만들고,
  2. future extension 뒤에도 낮은 rename/list 비용을 유지하며,
  3. matched SHUFFLE/TOKEN보다 >= 0.03 BPC를 개선해야 한다.
~~~

현재 GLIM-owned 양성은 local form/legality에 집중되어 있다. 위 세 조건을 만족한다는 증거는 없다.

## 최종 판정

~~~text
State       = CONDITIONAL_PASS_ONLY_WITH_SUPPLIED_RELATION_GRAPH
Write       = FAIL_AS_PERSISTENT_OPEN_WORLD_ADDRESS
Compose     = FAIL_WITHOUT_RETROACTIVE_REINDEX_OR_IMMUTABLE_ID
Read        = PASS_IFF_ROOTED_EMBEDDING_SET_IS_SINGLETON_AND_QUERY_GRAPH_IS_SUPPLIED
Credit      = FAIL_FOR_RAW_SEMANTIC_EDGE_AND_TARGET_GROUNDING
LegalOutput = CONDITIONAL_PASS_AFTER_SUCCESSFUL_READ

F1-F14 repetition = NO_NEW_RUN
static vectorless direct address = ESTABLISHED_CONDITIONALLY
raw GLIM semantic graph ownership = NOT_ESTABLISHED
open-world descriptor persistence = REFUTED_IN_GENERAL
READY_FOR_APPROVAL = NO
~~~

판정문:

~~~text
NEW_SINGLETON_DESCRIPTION_BOUND__A_RELATIONAL_DESCRIPTION_GIVES_VECTORLESS_DIRECT_READ_IFF_ITS_ROOTED_EMBEDDING_SET_IS_SINGLETON__AUTOMORPHIC_OCCURRENCES_CANNOT_BE_DISTINGUISHED__RAW_GLIM_DOES_NOT_OBSERVE_THE_REQUIRED_SEMANTIC_GRAPH__OPEN_WORLD_EXTENSION_BREAKS_DESCRIPTOR_PERSISTENCE_WITHOUT_UNIQUE_NAMES_OR_RETROACTIVE_LEDGER__NO_READY_CANDIDATE
~~~

GSDR의 singleton structural read는 유효한 부품으로 보존한다. 그러나 raw GLIM general predictor 후보로는
Write·Compose·Credit이 닫히지 않았다. 코드·학습·CPU·GPU를 열지 않는다.

## 다음 비동형 감사

다음에는 graph가 커져도 과거 node 이름을 바꾸지 않는 **extension-consistent dynamic canonical labeling**이
외부 ID 없이 가능한지 감사한다.

~~~text
필요조건:
  id_G(u) = id_(G extension H)(u) for every legal future extension H
  and id is invariant under graph isomorphism.

핵심 질문:
  incremental graph canonization이 과거 label reassignment 없이 persistent address를 만드는가,
  아니면 initial order/name이 없으면 future symmetry 때문에 불가능한가.

환원 차단:
  ordinary GLIM sequence order를 쓰면 exact position ID로 돌아가는지 반드시 분리한다.
~~~

## 1차 출처

- Krahmer, van Erk, Verleg, *Graph-Based Generation of Referring Expressions*: https://aclanthology.org/J03-1003/
- Croitoru and van Deemter, *A Conceptual Graph Approach for the Generation of Referring Expressions*: https://www.ijcai.org/Proceedings/07/Papers/395.pdf
- Krahmer et al., *Towards a "Backtracking" Incremental Algorithm for Referring Expression Generation*: https://aclanthology.org/P06-1131.pdf

## 내부 근거

- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_01_최종판정.md`
- `GLIM3_704_706_근본공학감사.md`
- `GLIM4_EFFICIENCY_GOAL_COMPLETION_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE84_RAPI_CERTIFIED_CREDIT_SYNTHESIS_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE86_NATURAL_CERTIFICATE_OWNERSHIP_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE110_PREDICTIVE_SYMMETRY_QUOTIENT_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE175_FORWARD_SCORE_INVERSE_ADDRESS_GAP_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE209_ASSOCIATIVE_KNOWLEDGE_GRAPH_LEDGER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE217_TWO_SIDED_ANCHOR_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE227_NATURAL_CONTENT_IDENTITY_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE263_SYNC_TREE_CODE_NO_FREE_ANCESTRY_CERTIFICATE_BOUND_2026-08-30.md`
