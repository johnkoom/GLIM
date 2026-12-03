# GLIM4-P 연속탐색 Cycle 104 — 자연 원문 paired signal의 질량·소유권 감사

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `REAL_PAIRED_SIGNAL_EXISTS__TOO_SPARSE_AND_TOKEN_INVARIANT_FOR_GENERAL_GLIM_GROUNDING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

사람이 만든 augmentation이 아니라 자연 원문에 함께 나타나는 정의·인용·반복·다중표현이
RAPI의 `E_p,D_p`를 감독하는 GLIM-owned internal auxiliary가 될 수 있는가?

## 1. 명시적 정의 — 진짜 양성이지만 매우 희소

과거 결과의 성공원인은 분명하다.

- GLIM3_109C: explicit-definition graph의 자동 발견·정확 연결·양방향 replay 통과
- GLIM3_109D: term-sense ledger와 provenance exact 통과
- GLIM3_109E: query-gated definition replay exact 통과, ordinary path 비열화 없음

즉 원문이 `용어의 뜻은 정의` 같은 주소·값·역질의를 명시하면 GLIM bit transport는 제대로
작동한다. 이는 RAPI의 형식이 공학적으로 허구가 아니라는 직접 양성이다.

그러나 같은 자료의 strict scanner는 `479,921,857` characters에서 raw match `1,457`개였다.
각 match가 주소 제한 최대 `96` frame 전부를 유효 예측질량이라고 과대계상해도

```text
upper mass = 1,457 * 96 / 479,921,857
           = 0.0002914474
           = 0.0291447%

5% / upper mass = 171.56x
```

이다. 이는 모든 자연 정의의 상한이 아니라 **통과한 strict explicit-definition route**의 낙관
상한이다. 이 경로만으로 일반 LM 5% 관문을 채운다는 주장은 수치상 닫힌다.

또한 GLIM3_105M/O의 broader discourse/definition mining은 label quality gate를 실패했고,
GLIM3_107C의 repeated-definition frozen binary relation key는 control을 못 이겼다. 더 넓히면
정의가 아닌 문장을 semantic pair로 오표지하는 문제가 먼저 나타났다.

## 2. 자연 반복관계 — 좁은 신호는 있으나 확증·소유권 실패

현재 유효한 GLIM3_130 V2 결과는 다음과 같다.

```text
repeated edges        = 171
queries               = 392
aligned accuracy      = 0.2193878
control p95 accuracy  = 0.125
aligned - control p95 = 0.0943878
bootstrap CI low/high = -0.0676924 / 0.1995480
```

따라서 `자연 반복에는 아무 신호도 없다`는 말은 틀리다. 그러나 술어 bracket bootstrap의
95% CI가 0을 걸쳐 사전관문은 실패했다. 더 근본적으로 exact occurrence·word edge·반복 identity가
주소를 공급하므로 state는 packed ledger이며 matched TOKEN에서도 같은 graph를 만들 수 있다.

## 3. 인용·괄호 병기·약어·번역쌍

이들도 원문 내부 paired signal이 될 수 있으나 형식상 두 갈래다.

```text
exact/표면 pair: punctuation·copy·co-occurrence가 주소를 공급 -> TOKEN-invariant ledger
semantic pair:   서로 다른 표현이 같은 뜻인지 먼저 판정 필요 -> missing abstraction/metric
```

Hangul proper-part가 해당 표면 marker를 더 짧게 검출할 수는 있어도, pair의 의미관계나 비국소
Read를 GLIM 고유하게 만들지 않는다. acronym/translation interpreter를 별도 공급하면 schema다.

## RAPI 여섯 메커니즘

| 항목 | natural paired route | 판정 |
|---|---|---|
| State | term-definition/repeated-edge bit graph | 정의 가능, corpus-growing |
| Write | explicit marker 또는 exact recurrence | 작동하나 주소 supplied |
| Compose | graph path/definition set merge | 작동 |
| Read | explicit query-gated replay | 통과한 양성 |
| Credit | exact reconstruction/heldout relation | 가능 |
| LegalOutput | GLIM-C | 가능 |
| 비동형성 | 없음 | exact graph/ledger |
| TRUE ownership | 없음 | TOKEN이 동일 pair를 보존 |
| 자연 질량 | strict route `<=0.0291%` | 5% 실패 |

## 판정

```text
맞음:
  자연 원문에는 외부 annotation 없이 쓸 수 있는 paired semantic seed가 실제로 있다.
  주소가 명시되면 GLIM의 저장·합성·역조회는 이미 성공했다.

틀림:
  이 seed의 존재가 general semantic grounding을 해결한다.
  explicit definition/repetition 성공이 canonical GLIM 소유 성공이다.

미확인:
  희소 explicit seed로 배운 relation law가 marker 없는 일반 문장에 GLIM 고유하게 전이된다.
```

마지막 미확인은 기존 107C와 reusable-law 감사에서 양성이 없었으므로 바로 실험하지 않는다.
그 전이를 가능하게 하는 비동형 `State/Write/Read` 식이 먼저 나와야 한다.

최종 상태는
`REAL_PAIRED_SIGNAL_EXISTS__TOO_SPARSE_AND_TOKEN_INVARIANT_FOR_GENERAL_GLIM_GROUNDING`.

## 현재 근거

- `glim3_109c_automatic_explicit_definition_graph_results.json`
- `glim3_109d_strict_automatic_explicit_sense_ledger_results.json`
- `glim3_109e_query_gated_explicit_meaning_replay_results.json`
- `glim3_105m_discourse_equivalence_mining_feasibility_results.json`
- `glim3_105o_strict_definition_mining_feasibility_results.json`
- `glim3_107c_repeated_definition_pivot_results.json`
- `glim3_130_natural_repeat_binary_read_results.json`
