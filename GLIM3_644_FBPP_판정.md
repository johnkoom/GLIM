# GLIM3-644 FBPP 판정

- 판정: **GENERIC MECHANISM PASS / GLIM OWNERSHIP FAIL**
- 2M, V384, context3, horizon4, 모든 팔 정확히 `1,024` state
- TRUE GLIM: `5.00012` BPC
- SHUFFLE: `5.01422` BPC
- Unicode: `5.01033` BPC
- unigram 대비 TRUE: `+1.32114` BPC
- SHUFFLE 대비 GLIM: `+0.01409` (문턱 `+0.030`)
- Unicode 대비 GLIM: `+0.01021` (문턱 `+0.030`)

## 판정

결정론적 fixed-budget 예측동치 분할 자체는 강하다. 그러나 15만 자 smoke의 GLIM
소유권 `+0.07768/+0.08846`은 200만 자에서 `+0.01409/+0.01021`로 줄었다.
따라서 저데이터 구조 prior는 있지만 GLIM 고유 scaling engine은 아니다.

## 닫는 범위

- state budget·context·horizon 튜닝, shuffle 3시드, 4배 확대 금지.
- 618의 random projection/state-count confound는 해소했다.
- predictive-state automaton의 일반적 이득을 GLIM 고유 이득으로 부르지 않는다.

## 근거

- `GLIM3_644_FBPP_SMOKE_20260823.json`
- `GLIM3_644_FBPP_2M_SEED618911_20260823.json`
- `GLIM3_644_FIXED_BUDGET_PREDICTIVE_PARTITION_LOCAL.py`
