# GLIM3 700 KPS fused CUDA 판정

## 결론

`KILL_KPS_SCREEN_GATE_FAIL`

| arm | heldout BPC |
|---|---:|
| TF | 5.45659161 |
| GI | 4.91026115 |
| TRUE | 4.87473726 |
| TOKEN | **4.85840130** |
| SHUFFLE | 4.87161160 |

- TF 대비 TRUE: `+0.58185434 BPC`, perplexity 비 `1.49677x` — 몸통 신호는 큼.
- GI 대비 TRUE: `+0.03552389 BPC` — 프로그램 사용 몫은 등록선 `+0.15` 실패.
- TOKEN 대비 TRUE: `-0.01633596 BPC`, paired CI95
  `[-0.022038, -0.010634]` — 임의 주소가 canonical보다 유의하게 우수.
- SHUFFLE 대비 TRUE: `-0.00312567 BPC`, CI95가 0을 포함.
- TRUE/TF wall time: `1.35328x` — 등록선 `<=1.25x` 실패.

NVRTC 융합 커널은 전방 오차 `5.96e-8`, gradient 최대오차 `2.38e-6`으로
PyTorch 기준과 일치했다. V4의 `3.34x`를 10-step에서 `1.236x`까지 줄였지만,
1,000-step 실측은 속도문을 넘지 못했다.

## 원인 경계

현재 KPS의 큰 이득은 GLIM 프로그램이 아니라 generic leaky tensor recurrence와
FFN 재배치가 소유한다. 프로그램 연산자는 고정 의사난수 행렬이고 학습되는 것은
역할별 세기뿐이라, 실제 제자 원시명령의 의미를 학습할 경로가 없다. 모든 KPS 팔이
canonical GLIM58 입력도 공유하므로 이번 대조는 입력표가 아니라 상태전이 주소만
분리한다.

따라서 700의 mode/decay/FFN/gate 튜닝, 3시드, 4배 데이터 확대는 금지한다. 다음
허용 축은 692의 단일 4D 프로그램 상태를 재실행하는 것이 아니라, 실제 원시명령을
초·중·종 독립 tensor mode의 학습 가능한 작용자로 실행하고 모든 팔의 입력을 동일한
scratch lexical 경로로 맞춘 별도 구조뿐이다.

## 근거

- `GLIM3_700_KPS_FUSED_CUDA_AUDIT.json`
- `GLIM3_700_KPS_FUSED_CUDA_RUNTIME_PROBE.json`
- `GLIM3_700_KPS_FUSED_CUDA_SCREEN_ANCHORS_TI.json`
- `GLIM3_700_KPS_FUSED_CUDA_SCREEN_ROLES_3060.json`
- `GLIM3_700_KPS_FUSED_CUDA_SCREEN_MERGED.json`

