# GLIM4-P 연속 이론탐색 61차 — 자연 binding 증분신호 전수 재선별

작성일: 2026-08-29  
상태: `WHOLE_ARM_MARGINS_REJECTED__MAX_NONLEDGER_INCREMENTAL_OWNERSHIP_NEAR_ZERO`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_61
```

## 목적

여러 1M 결과 JSON의 전체 TRUE-SHUFFLE/TOKEN BPC 차이는 GLIM base·local comparator·legal
path 이득까지 섞는다. 현재 GOAL에 필요한 것은 **새 비국소 binding 모듈만의 증분**이다.
따라서 저장소의 대표 자연 결과를 결과 JSON에서 다시 분리했다.

## 증분 결과

| 자연 모듈 | TRUE 증분 BPC | SHUFFLE | TOKEN | TRUE 고유 증분 판정 |
|---|---:|---:|---:|---|
| Boolean relation kernel | `+0.007581` | `+0.005718` | `+0.007399` | `+0.000182` |
| live component binding | `+0.000968` | `+0.000711` | `+0.000361` | `+0.000257` |
| canonical labeled far, 10M | `+0.028017` | `+0.028370` | `+0.016629` | `-0.000353` 대 SHUFFLE |
| sparse multihorizon extension | `-0.003959` | `-0.005780` | `-0.005207` | 모듈 자체 악화 |
| morphology connection | `-0.078558` | `-0.084044` | `-0.125099` | 모듈 자체 악화 |
| predictive quotient connection | `-0.028605` | `-0.049164` | `-0.062336` | 모듈 자체 악화 |

모든 값은 각 arm의 자체 local/comparator 위에 새 binding 연산만 추가한 차이다. 전체 arm
margin이 `0.1~0.3 BPC`여도 위 증분이 작거나 음수이면 새 relation state가 소유한 성과가 아니다.

## 장부 예외

40M confidence-gated dual rail에서 canonical fallback을 exact rail에 추가한 증분은

```text
TRUE    +0.016535 BPC
SHUFFLE +0.006381 BPC
TOKEN   +0.004826 BPC
```

으로 TRUE 고유 증분이 최대 약 `+0.010155 BPC`다. 하지만 이 판은 exact path trie와
hash table을 함께 사용했고 arm 종료 working set이 약 `2.95~3.00 GB`였다. TRUE 총 gain도
등록선 `0.15`에 못 미친 `0.110649 BPC`로 40M에서 KILL됐다. 따라서 이는 작은 canonical
fallback 양성이지 비장부 GLIM-P가 아니다.

## 새 결론

```text
현재 자연 결과에서
비장부 binding 모듈의 matched incremental TRUE ownership >= 0.03 BPC
= 0건
```

61차 이후 전체 arm margin이나 base code 차이를 자연 binding 양성으로 다시 인용하지 않는다.
가장 강한 실제 GLIM 고유분은 exact ledger 옆의 작은 fallback이고, 그것도 GOAL 문턱의 약
1/3이다.

## 다음 탐색 제한

기존 natural module의 폭·거리·후보수·학습량을 조정하지 않는다. 다음 후보는 기존 comparator
신호를 재조합하지 말고, `Write/Read`의 **새 증분이 왜 controls보다 최소 0.03 BPC 커지는지**를
자연 구조 또는 외부 양성으로 먼저 제시해야 한다.

## 권위 결과

- `GLIM4_01_BOOLEAN_RELATION_ATTENTION_KERNEL_1M.json`
- `GLIM4_01_LIVE_COMPONENT_BINDING_CIRCUIT_1M.json`
- `GLIM4_01_CANONICAL_LABELED_ADDRESS_SCALE_10M.json`
- `GLIM4_01_SPARSE_MULTIHORIZON_ADDRESS_MEMORY_1M.json`
- `GLIM4_01_PERSISTENT_MORPHOLOGY_CONNECTION_TRANSDUCER_1M.json`
- `GLIM4_01_PREDICTIVE_QUOTIENT_BIT_AUTOMATON_1M.json`
- `GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_SCALE_40M.json`

