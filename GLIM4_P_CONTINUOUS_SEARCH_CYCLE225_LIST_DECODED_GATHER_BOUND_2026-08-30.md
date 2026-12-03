# GLIM4-P 연속탐색 Cycle 225 — list-decoded Gather 경계

날짜: 2026-08-30  
판정: `NEW_LIST_ROUTE_BOUND__NOISE_COLLAPSE_AVOIDED_BY_PAYING_EDGE_BITS_AND_QUERY_DEGREE__PAIR_BIRTH_STILL_MISSING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

Cycle222의 exact common key는 joint-support graph에 잡음 edge 하나만 생겨도 component가 합쳐진다.
query가 단 하나의 공통주소가 아니라 정답 row를 포함하는 작은 후보목록만 복구하게 하면 이 문제를 피할 수 있는가?

## list Gather

source route 후보를 `A`, later query observable을 `Q`라 하고, 관측된 source-query pair를 이분그래프
`H=(A union Q,E)`의 edge로 둔다.

```text
Gather(q) = N_H(q)
L(q)      = |N_H(q)|
recall    = P(a* in N_H(q))
```

exact component ID와 달리 noise edge는 모든 component를 합치지 않고 해당 query의 후보 하나만 늘린다.
따라서 list route는 exact common key보다 강건한 완화다. source coding with side information의 list decoding도
unique decode 대신 후보목록을 만들고 추가 정보로 정답을 고르는 구조이며, zero-error side-information 문제는
confusability graph가 구별에 필요한 비용을 결정한다.

그러나 GLIM에서는 encoder가 정답 syndrome/CRC를 따로 보내지 않는다. `N_H(q)`에서 어느 row가 현재 source인지
고르는 추가 law가 없으면 Aggregate는 후보들을 섞을 수밖에 없다.

## 지불해야 하는 정확한 비용

```text
B_total = bits(route law) + bits(pair support E) + bits(query index)
        + bits(value/exception ledger)

ReadCost(q) >= L(q)
```

edge를 원문 pair마다 저장하면 `pair support + query index`는 Cycle68의 양방향 incidence/relation ledger다.
고정 window가 edge를 만들면 gapped/co-occurrence n-gram, schema가 만들면 supplied relation, similarity가 만들면
vector router다. 즉 list 허용은 pair의 탄생법칙을 만들지 않는다.

또한 자연언어의 공통 function word, 다의성, 반복 marker는 높은 degree hub가 된다. 후보 수가 전체 row에
비례하면 정확키 붕괴를 피했을 뿐 Gather가 사실상 장부 scan으로 바뀐다.

## 여섯 메커니즘

```text
State:       raw GLIM source/query nodes + support edges/index + value/exception ledger
Write:       검증된 source-query pair edge와 source value를 기록
Compose:     edge/index union + boundary pair replay + exact duplicate merge
Read:        q에서 N_H(q)를 읽고 bounded candidate value만 Aggregate
Credit:      next-bit NLL + miss penalty + list-size penalty + total description bits
LegalOutput: GLIM-C prefix-free legal normalize
```

역할은 비중복이다.

```text
learner = shared edge-generation/route law
ledger  = residual pair support + Value/Exception
GLIM-C  = LegalOutput
```

하지만 현재 learner가 생성하는 shared GLIM edge law가 없으므로 실 구현은 전부 ledger가 소유한다.

## GLIM ownership 관문

list Gather를 후보로 다시 열려면 자연자료에서 아래를 동시에 만족해야 한다.

```text
recall                                      >= 0.95
E[L(Q)]                                    <= 64 and o(total rows)
natural nonlocal query mass                 >= 5%
I(Y; Gather | ledger, exact suffix, local)  >= 0.03 BPC
TRUE - max(SHUFFLE, TOKEN) matched gain      >= 0.03 BPC
B_total(TRUE)                               < B_total(TOKEN), B_total(SHUFFLE)
```

특히 TOKEN도 동일 pair support와 동일 index budget을 가져야 한다. raw GLIM proper-part가 edge를 더 적은
법칙으로 생성하거나 같은 recall에서 degree를 낮추지 못하면 GLIM 고유 이득이 아니다.

## 근본·형식·공학 판정

```text
근본:
  raw GLIM은 문자 내부 공유법칙으로 edge description을 줄일 가능성은 있으나 아직 자연 비국소 edge law가 없다.

형식:
  exact key의 component collapse는 bounded list로 완화되지만 pair-support 정보하한은 사라지지 않는다.

공학:
  postings/adjacency index는 빠른 장부다. 압축될 수는 있어도 관계를 모르는 채 생성하지는 못한다.

generic 부분:
  inverted index, incidence graph, list decoding, graph coloring/confusability.

GLIM 고유분:
  proper-part 법칙이 E를 재생성하거나 query degree를 matched TOKEN보다 낮추는 부분만 인정한다.
```

## 판정

```text
맞음:
  작은 후보목록은 exact common-key의 단일 noise-edge 전체합병을 피한다.
  learner=Route/Law, ledger=Value/Exception 분리와 잘 맞는다.

틀림:
  list decoding 자체가 pair site 또는 GLIM route law를 발명한다.
  adjacency/postings 장부가 장부 없는 의미검색이다.

미확인:
  자연 비국소 관계에서 GLIM proper-part가 matched TOKEN보다 작은 E 설명과 작은 degree를 동시에 만드는 법.
```

코드·학습·CPU·GPU는 열지 않는다. 다음은 exact key, bounded list, adaptive query가 각각 무엇을 반드시
지불하는지 하나의 common-route 삼분경계로 묶어, 빠져나갈 수 있는 네 번째 계열이 있는지 감사한다.

## 1차 출처

- Ali & Kuijper, *Source Coding With Side Information Using List Decoding*:
  https://arxiv.org/abs/1001.2805
- Koulgi et al., *On Zero-Error Source Coding with Decoder Side Information*:
  https://web.ece.ucsb.edu/publications/rose/pubs/pub40-T-IT1-03.pdf

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE58_LEFT_INVERSE_BINDING_INFORMATION_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE68_SELF_DUAL_RELATION_QUERY_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE212_RECENT_SPARSE_MEMORY_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE214_EXPLICIT_LEDGER_NECESSITY_AND_GATHER_AGGREGATE_SPLIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE222_GACS_KORNER_COMMON_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE224_NATURAL_REDUNDANT_RELATION_WITNESS_AUDIT_2026-08-30.md`
