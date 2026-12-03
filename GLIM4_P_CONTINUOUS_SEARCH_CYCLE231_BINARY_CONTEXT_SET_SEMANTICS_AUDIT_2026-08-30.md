# GLIM4-P 연속탐색 Cycle 231 — binary context-set semantics 감사

날짜: 2026-08-30  
판정: `BLOCKED_REPEAT__BINARY_CONTEXT_SETS_ARE_INCIDENCE_LEDGER_OR_COMPRESSED_VECTOR_ROUTE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 후보

실수 embedding 대신 각 source의 raw GLIM context occurrence 집합을 sparse bitmap/posting으로 그대로
보존한다. 의미는 좌표값이 아니라 observable context set이며 query는 교집합·포함·Jaccard·Boolean closure로
후보를 고른다.

```text
State = GLIM object × context incidence + compressed postings
Write = observed raw context edge append
Read  = current context set과 overlap이 큰 object/value rows Gather
```

GLIM literal provenance가 사라지지 않는다는 점은 맞다.

## 기존 계열 환원

1. incidence 전부를 보존하면 context graph/relation ledger와 inverted index다.
2. Galois closure/implication만 보존하면 Cycle30 FCA이며 referent와 frequency를 합쳐 식별성을 잃는다.
3. exact suffix/order feature를 늘리면 Infini-gram/context ledger다.
4. bag overlap이면 Cycle75 document-usage/Jaccard다. 97.7~98.0% 발동했지만 정확도는 36.7~41.0%로
   comparator 48.7~50.7%보다 낮았다.
5. feature weight/conjunction을 배우면 Cycle76의 kNN/information-gain, concept lattice, Boolean clause,
   decision tree 중 하나다.

즉 binary storage는 vector preprocessing을 피하지만 relation birth와 current-query selector를 만들지 않는다.

## 2026 binary retrieval 문헌 대조

ACL 2026 IKE는 dense LLM embedding을 learning-free binary code로 바꿔 최대 16배 memory, 16.7배 retrieval
속도 이득을 보고했다. 그러나 의미구조는 upstream LLM embedding이 이미 만들었고 binary layer는 그
geometry를 압축한다.

이는 binary라는 물리형식만으로 raw symbolic meaning이 생기지 않는 직접 최신 사례다.

```text
LLM embedding -> Isolation Kernel -> binary embedding -> ANN
```

GLIM이 금지한 `vector preprocessing에서 원구조 소실`을 해결하지 못한다.

## 여섯 메커니즘

```text
State:       raw context incidence bitmaps + posting/value ledger
Write:       observed object-context edge 추가
Compose:     bitmap/posting union + boundary incidence
Read:        intersection/Jaccard/Boolean closure로 bounded candidates
Credit:      next-bit NLL + index/list/ledger bits
LegalOutput: GLIM-C legal normalize
```

Compose는 되지만 Read의 relevance law가 exact overlap이면 surface cache, learned metric이면 embedding/feature
model이다.

## GLIM ownership

whole-character context edge는 TOKEN이 그대로 복제한다. proper-part edge만 TRUE 고유일 수 있지만 기존
fragment graph의 TRUE margin은 SHUFFLE `+0.009771`, TOKEN `+0.012238 BPC`로 `0.03` 관문 미달이다.
bitmap codec 자체도 symbol assignment와 무관한 generic storage다.

## 판정

```text
맞음:
  sparse binary context set은 GLIM literal provenance를 보존하며 큰 장부를 효율화할 수 있다.

틀림:
  binary이므로 vector semantics와 본질적으로 달라 relation/query birth가 자동 해결된다.
  IKE의 효율 양성이 raw GLIM-only semantic 양성이다.

미확인:
  proper-part incidence만으로 matched TOKEN보다 강한 nonlocal selector를 만드는 새 Boolean law.
```

bitmap 종류, Jaccard threshold, hash 수, feature weight를 바꾼 코드는 열지 않는다. 다음은 저장형식이 아니라
`source와 query에 동일하게 작용하는 relation-preserving transformation`을 raw stream에서 관측할 수 있는지
감사한다.

## 1차 출처

- Zhang et al., *LLMs Meet Isolation Kernel: Lightweight, Learning-free Binary Embeddings for Fast Retrieval*:
  https://aclanthology.org/2026.findings-acl.666/

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE30_FORMAL_CONCEPT_LATTICE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE68_SELF_DUAL_RELATION_QUERY_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE75_SURFACE_RETRIEVAL_DIRECT_COPY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE76_MEMORY_BASED_GLIM_FEATURE_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE230_BOUNDARY_CONTEXT_CHOICE_LEDGER_REPEAT_BLOCK_2026-08-30.md`
