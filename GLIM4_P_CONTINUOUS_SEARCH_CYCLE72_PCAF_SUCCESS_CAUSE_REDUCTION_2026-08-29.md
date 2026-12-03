# GLIM4-P 연속 이론탐색 72차 — PCAF sparse causal memory 성공원인 환원

작성일: 2026-08-29  
상태: `SPARSE_CAUSAL_MEMORY_BEATS_MATCHED_TRANSFORMER__SEMANTIC_RESOLVER_IS_VECTOR`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_72
```

## 새 외부 양성

2026 `Parallel Causal Associative Fields`는 현재 sequence 안에 causal successor record를 쓰고,
hash bucket에서 최대 `K`개만 읽는 sparse memory를 local parametric path와 결합했다.

303M, context 2048의 보고값은 다음과 같다.

```text
WikiText-103 PPL: PCAF-semantic 36.31 vs dense Transformer 47.49
PG-19 PPL:        PCAF-semantic 52.45 vs dense Transformer 53.84
throughput:       PCAF 0.61~0.62M tok/s vs dense 0.43M tok/s
```

즉 주소와 successor를 분리한 bounded sparse read가 단순 아이디어가 아니라 matched Transformer를
이길 수 있는 자연 LM 원리라는 강한 외부 증거다.

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM 비트를 보존하며 동적 의미·문맥 관계를 선택 읽는 고유 일반 예측기관.

미해결 병목:
  exact suffix miss에서도 작동하는 비벡터 semantic selector.

후보에 주는 직접 메커니즘:
  전체 장부를 의미검색하지 않고, cheap discrete route로 K개를 먼저 고른 뒤
  K개 안에서만 explicit relation resolver를 실행한다.

직접 측정값:
  cache-only 증분 PPL/BPC, route/resolver/gate ablation, K, visited records,
  TRUE/SHUFFLE/TOKEN, memory·latency·energy.

범위 이탈 방지:
  long-context next-choice memory primitive 자체를 감사한다.
```

## 실제 상태대수

PCAF record는

```text
rec_i = (address a_i, continuous key k_i, successor token v_i)
```

다. address는 local n-gram hash 또는 hidden-state semantic bucket이고, bucket 안 후보는
`q_T dot k_i`로 다시 점수화한다. 최종 cache 분포는 hidden-state learned gate로 local model과
섞인다.

```text
State:
  local neural hidden + sequence-local successor record cache.

Write(address,value):
  address/hash와 continuous key를 별도 저장하고 value는 실제 successor token.

Compose:
  local convolution state와 cache distribution을 dense residual/gate로 결합.

Read:
  bucket으로 K개 선택 후 continuous q/k dot-product softmax.

Credit:
  전체 autoregressive cross-entropy가 local path, key/query, semantic route, gate에 전달.

LegalOutput:
  dense token softmax이며 GLIM-C가 아님.
```

## 성공원인의 정확한 분해

```text
causal successor records
+ address/value separation
+ bounded K retrieval
+ local compositional fallback
+ learned reliability gate
```

PCAF의 핵심 공학 이득은 모든 과거 token pair를 score하지 않고 후보를 미리 줄이는 데 있다.
read cost는 논문식으로 `O(T + Kd)`이며 dense attention의 `O(T^2 d)`와 다르다.

## vector-free로 옮길 때 남는 두 칸

PCAF는 우리 병목을 없애지 않고 더 정확히 둘로 나눈다.

1. **candidate route**: n-gram hash는 discrete하고 빠르지만 표면형이 다른 문맥을 못 묶는다.
2. **candidate resolution**: semantic route와 bucket 내부 판별은 hidden vector, projection,
   dot product가 소유한다.
3. **reliability gate**: cache를 믿을지도 hidden vector 함수가 결정한다.

논문도 exact token hash가 paraphrase를 못 묶는다고 명시하고, 가장 좋은 semantic route는
hidden-state similarity를 사용한다. local path도 token embedding, convolution, MLP, dense
output head다. 따라서 PCAF-semantic은 사용자가 금지한 vector 의미기관이다.

## GLIM으로 남길 수 있는 양성 골격

```text
GLIM local LCC prior
+ raw occurrence successor record W(T)
+ canonical suffix hash candidate route
+ bounded K nonvector relation resolver   <- 아직 없음
+ evidence-count reliability gate         <- 아직 없음
+ GLIM-C legal output
```

여기서 새로 얻은 중요한 제한은 `global query가 장부 전체를 직접 이해할 필요는 없다`는 점이다.
discrete route가 K개로 줄이면 비벡터 proof/set algorithm도 bounded cost에서 검사할 수 있다.
다만 resolver의 관계 predicate를 미정 블랙박스로 두면 후보가 아니다.

## 과거 실패와의 차이·겹침

| 요소 | 가장 가까운 GLIM 계열 | 판정 |
|---|---|---|
| n-gram hash route | order64/LCC/Infini-gram | 이미 성공한 exact local route |
| successor record | cache/ledger/CBPD leaf | 저장 자체는 해결됨 |
| vector q/k resolver | XNOR attention·RWKV/mLSTM | 금지된 의미기관 |
| hidden gate | surprise/cache selector | 기존 실패 또는 vector controller |
| bounded K two-stage read | 기존 전체 proof saturation과 다름 | 새 공학적 탐색폭 제한으로 보존 |

PCAF를 GLIM bit로 단순 치환하는 것은 새 가설이 아니다. 그러나 `cheap exact route -> bounded
nonvector resolver`라는 분업은 CBPD의 `O(T^2 R)` proof 폭발을 피할 수 있는 새 설계조건이다.

## 근본·형식·공학 카드

- 근본 구조: GLIM raw suffix를 discrete route와 legal output에 직접 쓸 수 있다.
- 형식 계약: occurrence provenance와 address/value 분리는 가능하나 resolver/Compose가 비어 있다.
- 공학 경로: K-bounded read는 full attention·full proof보다 작고 같은 장치 실측 가능하다.
- generic 부분: sparse cache, hash bucket, local fallback, learned mixture.
- GLIM 고유분: local LCC route의 matched 우위만 확인됐고 semantic resolution은 미확인이다.
- 미확인 주장: 비벡터 resolver가 PCAF의 continuous q/k를 대체할 수 있다는 것.

## 판정

```text
맞음:
  sparse causal successor memory가 matched Transformer보다 좋아질 수 있다.
  candidate route와 value resolution을 분리하는 것이 load-bearing 원리다.

틀림:
  PCAF의 승리를 비벡터 또는 GLIM 고유 승리로 계산하는 것.

판정:
  NEEDS_NONVECTOR_BOUNDED_CANDIDATE_RESOLVER
```

아직 `Read` predicate와 `Credit`이 비어 있어 READY가 아니다. 코드·학습·GPU는 열지 않는다.
다음 탐색은 장부 전체 semantic search가 아니라, exact route가 낸 K개 raw occurrence 사이에서
현재 문맥과 맞는 관계를 vector 없이 판별하는 연산 하나로 좁힌다.

## 외부 근거

- https://arxiv.org/abs/2606.10435

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE64_PARAMETER_LEDGER_COST_SEPARATION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE67_SPARSE_RELATION_GRAPH_QUERY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE70_NATURAL_REGULARITY_LOCALIZATION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE71_INFINIGRAM_LEDGER_REDUCTION_2026-08-29.md`
- `GLIM4_P_CBPD_PRE_EXPERIMENT_REDUCTION_2026-08-29.md`

