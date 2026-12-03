# GLIM3 683 GTQIM 판정

## 결론

`KILL_GTQIM_SCREEN_GATE_FAIL`

20M급 동일예산 판에서 범용 몸통의 큰 이득은 확인됐지만, 등록한 GLIM 소유권
문턱을 넘지 못했다.

| arm | heldout BPC |
|---|---:|
| TF | 5.45685959 |
| TRUE | **5.25784683** |
| SHUFFLE | 5.28281641 |

- `TF - TRUE = +0.19901276 BPC`: 대형 몸통 문턱 `+0.15` 통과
- `SHUFFLE - TRUE = +0.02496958 BPC`: GLIM 소유권 문턱 `+0.03` 실패
- 파라미터: TF `20,294,400`, GTQIM 각 arm `20,267,541` (`-0.1323%`)
- step0 role-arm 오차 `0`, future-prefix 오차 `5.81e-6`, finite PASS
- 실행 장치: RTX 3060 Ti UUID `GPU-05c876f0-2ac7-8e9f-f7b0-55d4d0b9aa13`

따라서 query-conditioned temporal-basis body는 강한 범용 후보로 남기되, additive
GLIM key injection을 GLIM 고유 초고성능 엔진으로 승격하거나 인접 gate/basis를
튜닝하지 않는다. 다음 후보는 GLIM 부분주소가 기억의 물리적 bank topology를
직접 결정하는 별도 계열이어야 한다.

## 증거

- `GLIM3_683_GTQIM_LOCAL.py`
- `GLIM3_683_GTQIM_SMOKE_V2.json`
- `GLIM3_683_GTQIM_FULL_PLATE_PROBE.json`
- `GLIM3_683_GTQIM_SCREEN_SEED683101.json`

