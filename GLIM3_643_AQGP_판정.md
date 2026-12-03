# GLIM3-643 AQGP 판정

- 판정: **FAIL / 300-step 종료**
- BASE: `5.402854` BPC
- TRUE: `5.401825` BPC
- SHUFFLE: `5.403966` BPC
- 총 이득 `BASE-TRUE`: `+0.001029` (문턱 `+0.030`)
- GLIM 소유권 `SHUFFLE-TRUE`: `+0.002141` (문턱 `+0.015`)
- 파라미터: 모든 팔 `3,814,087`
- 코드 SHA256: `5159f9ef6470bd7d07522cc2733bbd5ab671b28fed65a0266659538ec371bc2c`

## 원인 판정

사영의 멱등성, nullspace 보존, 동일 gradient norm, 동일 초기값과 그룹 크기는
통과했다. 그러나 TRUE의 gradient 방향 cosine이 초반 `0.965`에서 빠르게 `~1`로
붙었다. GLIM quotient 공통 방향이 원래 AdamW 방향과 거의 중복되어 학습 궤적을
유의하게 바꾸지 못했다.

## 닫는 범위

- lambda 크기·감쇠기간 튜닝, 1K, 3시드, 50M 확대 금지.
- optimizer에서 정적 GLIM 그룹 공통 gradient를 단순 가속하는 계열을 닫는다.
- 작은 양수 점추정은 사전등록 문턱에 크게 못 미치므로 승격 근거가 아니다.

## 근거

- `GLIM3_643_AQGP_BASE_300STEP_20260823.json`
- `GLIM3_643_AQGP_TRUE_300STEP_20260823.json`
- `GLIM3_643_AQGP_SHUFFLE_300STEP_20260823.json`
- `GLIM3_643_ANNEALED_QUOTIENT_GRADIENT_LOCAL.py`
