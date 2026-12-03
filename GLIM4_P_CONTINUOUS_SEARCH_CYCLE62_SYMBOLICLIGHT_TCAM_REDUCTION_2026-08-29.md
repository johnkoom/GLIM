# GLIM4-P 연속 이론탐색 62차 — SymbolicLight TCAM/SNN 환원

작성일: 2026-08-29  
상태: `LATEST_SPARSE_TCAM_CONFIRMS_OLD_FAILURE_FAMILY__NO_REOPEN`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_62
```

## 조사 대상

2026 `SymbolicLight`는 sparse ternary content-addressable memory, LIF spike encoder,
Bayesian decoder로 dense attention을 대체하려 한 168M 자연 언어모델이다. GLIM의 과거
SNN/TUSCAM과 가장 가까운 최신 외부 실험이라 성공원인과 실패원인을 환원했다.

## 여섯 메커니즘

- `State`: sparse TCAM rows와 spike state.
- `Write`: token embedding에서 만든 key/value를 TCAM에 저장.
- `Compose`: spike-gated associative accumulation.
- `Read`: ternary content match 뒤 여러 row를 aggregate.
- `Credit`: gradient training.
- `LegalOutput`: Bayesian vocabulary decoder이며 GLIM-C가 아니다.

## 결과와 환원

TinyStories의 parameter-matched GPT-2 대조에서 보고된 validation PPL은 SymbolicLight
`7.58`, GPT-2 `4.12`다. 활성 sparsity는 `87~91%`였지만 품질 열세와 실제 same-device
energy 우위는 별개다.

```text
SymbolicLight = token embedding + sparse TCAM ledger + dense training + Bayesian head
```

이는 새 memory algebra가 아니라 TUSCAM/SNN/CAM의 외부 자연판이다. GLIM literal을 직접
쓰지 않고 token embedding이 address를 만들며, row별 key/value 저장은 58차 정보하한을
정면으로 지불한다.

## 저장소 실패사와 일치

- TUSCAM은 address/content row와 matching을 bit hardware로 바꾼 CAM이었다.
- BREM58 top-16 slot은 `-0.002381 BPC`, HOLA exact KV는 `+0.009680 BPC`에 그쳤다.
- PLSB의 합성 성공은 marker가 write/read를 지정한 경우이며 자연 self-born address가 아니다.
- spike/ternary/sparsity는 F10/F11에 따라 의미선택이나 에너지 우위를 자동 제공하지 않는다.

## 판정

`BLOCKED_REPEAT__LATEST_EXTERNAL_NATURAL_RESULT_REINFORCES_TCAM_SNN_CLOSURE`.

TCAM 폭, spike sparsity, Bayesian head, ternary mask를 바꾼 GLIM4_SNN 실험은 열지 않는다.
최신 외부 결과도 현재 병목인 self-born address와 비장부 write를 해결하지 않았다.

## 문헌

- https://ssrn.com/abstract=6427719

## 내부 근거

- `GLIM3_715_TUSCAM_제안서.md`
- `GLIM_147_가변희소사건기억_사전감사_2026-08-22.md`
- `GLIM4_02_PLSB_VS_RWKV_MATCHED_POST_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE58_LEFT_INVERSE_BINDING_INFORMATION_BOUND_2026-08-29.md`

