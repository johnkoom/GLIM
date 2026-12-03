# GLIM4-P 연속 이론탐색 65차 — conditional memory 성공원인 환원

작성일: 2026-08-29  
상태: `MEMORY_SCALING_VALID__DENSE_GLOBAL_QUERY_IS_LOAD_BEARING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_65
```

## 새 외부 양성

2026 `Conditional Memory via Scalable Lookup`의 DSE는 local n-gram을 deterministic hash로
거대한 embedding table에 연결했다. 총 parameter와 active FLOPs를 맞춘 비교에서 sparse
expert 용량의 약 `20~25%`를 lookup memory로 돌렸을 때 pure MoE보다 validation loss가
좋았고, 10B 구간 예시는 `1.7248 -> 1.7109`였다.

table 크기를 늘릴 때 token당 lookup 수는 고정되므로 계산량이 증가하지 않았고, 논문은
100B-parameter table을 host memory로 offload한 naive 구현에서도 throughput overhead가
`3%` 미만이라고 보고했다.

이는 사용자 가설의 핵심을 지지한다.

```text
모든 지식을 작은 계산 몸통에 압축할 필요는 없다.
큰 sparse memory와 작은 active computation을 분리하면 더 좋은 비용배분이 가능하다.
```

## 실제 성공원인

DSE의 주소와 query는 같은 것이 아니다.

1. local n-gram hash는 O(1)로 **후보 memory row**만 찾는다.
2. hash collision과 polysemy 때문에 row만으로는 현재 의미에 맞는지 알 수 없다.
3. 앞선 Transformer layer가 만든 global hidden state를 query로 쓰고, retrieved embedding을
   key/value projection한 dense dot-product gate가 관련 없는 memory를 억제한다.
4. 선택된 dense value를 다시 convolution과 Transformer residual stream에 쓴다.

따라서 memory scaling 양성은 `장부 단독 사고`의 양성이 아니다. 성공식은 다음이다.

```text
static local lookup memory
+ dense global-context query/gate
+ Transformer reasoning body
```

논문 자체도 memory가 early-layer static recall을 맡아 attention과 depth를 higher-level reasoning에
남기는 분업으로 해석한다.

## GLIM으로 직접 옮길 때의 환원

| DSE 요소 | GLIM 치환 | 기존 계보 |
|---|---|---|
| n-gram deterministic hash | raw GLIM suffix/program 주소 | GLIM4-01, LCC, CTW/PPM |
| massive embedding row | next-choice count 또는 bit continuation | exact ledger/cache |
| multi-head hash | XOR/count-min collision 완화 | hashed context table |
| dense global query gate | 비벡터 proof/query로 교체 필요 | 현재 미해결 병목 |
| Transformer residual reasoning | 제거하면 static lookup만 남음 | 절대 BPC 천장 |

GLIM 주소와 bit continuation으로 바꾸는 앞 세 칸은 이미 실험한 장부 계열이다. 마지막 두
칸을 없애면 DSE의 load-bearing semantic filter와 reasoning body가 사라진다. 그대로 두면
사용자가 피하려는 vector predictive state가 의미를 소유한다.

## 여섯 메커니즘 감사

- `State`: massive dense lookup parameters + Transformer hidden/KV.
- `Write`: training gradient가 hashed n-gram embedding row를 갱신한다.
- `Compose`: dense residual/attention이 retrieved value와 global context를 합친다.
- `Read`: deterministic row fetch 뒤 hidden-to-key dot-product gate.
- `Credit`: ordinary next-token gradient.
- `LegalOutput`: dense vocabulary head이며 GLIM-C가 아니다.

비벡터 GLIM 후보로는 `Read`와 `Compose`가 비어 있다.

## 보조 음성

2025 `Long-Tail Crisis in Nearest Neighbor Language Models`는 큰 datastore가 low-frequency target
예측을 개선한다는 통념을 검사했고, 실제 이득은 주로 high-frequency token에서 나왔다고
보고했다. 따라서 `큰 장부가 GLIM OOV/희귀어를 자동 해결한다`는 확대도 금지한다.

## 성공원리에서 남기는 것

```text
보존할 원리 A:
  static recall과 dynamic reasoning을 같은 parameter에 억지로 압축하지 않는다.

보존할 원리 B:
  memory 크기와 token당 active lookup 수를 분리한다.

GLIM affordance:
  raw literal 주소, legal choice output, exact LCC compaction.

아직 없는 능력:
  dense hidden 없이 retrieved relation을 현재 문맥과 맞춰 거르는 query.
```

## 판정

사용자의 `큰 장부 + 작은 파라미터` 방향은 최신 자연 LM 증거와 맞는다. 그러나 DSE의
성공원인을 정직하게 옮기면 **장부보다 query/reasoning body가 더 어려운 병목**으로 남는다.

`GLIM suffix hash + bit count row`를 새 이름으로 재실험하지 않는다. 다음 후보는 memory
용량이 아니라, raw GLIM ledger 위에서 dense hidden을 대체하는 비동형 global-context query
연산을 먼저 제시해야 한다.

## 근본·형식·공학 카드

- 근본 구조: GLIM literal과 legal grammar는 주소·출력으로 직접 유지 가능.
- 형식 계약: memory row만으로는 selective Read와 관계 Compose가 없다.
- 공학 경로: sparse O(1) lookup/offload 가능성은 양성이지만 동일 장치에서 별도 실측 필요.
- generic 부분: n-gram lookup, dense query gate, reasoning body.
- GLIM 고유분: LCC exact compaction과 matched TRUE 주소 이득만 확인됨.
- 미확인 주장: 비벡터 query가 DSE의 dense gate를 대체하며 품질을 유지한다는 주장.

## 외부 근거

- https://aclanthology.org/2026.acl-long.226/
- https://aclanthology.org/2025.findings-naacl.331/

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE64_PARAMETER_LEDGER_COST_SEPARATION_2026-08-29.md`
- `GLIM4_LCC_FINAL_ALGORITHM_SPEC_2026-08-26.md`
- `GLIM4_P_CBPD_1_10_50_VERDICT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE21_CONTEXT_MIXER_REDUCTION_2026-08-29.md`
