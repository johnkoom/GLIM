# GLIM3-642 CESQ 판정

- 판정: **FAIL / 300-step 즉시 종료**
- IND heldout BPC: `5.471276`
- CESQ heldout BPC: `5.504998`
- 사전등록 이득 `IND-CESQ`: `-0.033721` (통과선 `+0.030`)
- 동일 파라미터: 양쪽 `3,816,135`
- 코드 SHA256: `891fd344e694b6e833aa7ee85bda365758d473a9455c2cb61dad9922b7f47a39`

## 원인 판정

prefix 누적 오차 보존과 인과성은 self-test를 통과했다. 그러나 오차 펄스가
후속 위치로 이동해 언어모델에 필요한 사건 시점 정렬을 훼손했다. 누적량 보존은
시점 보존이 아니므로, CESQ의 수학적 성질이 다음 토큰 예측 이득으로 이어지지 않았다.

## 닫는 범위

- 이 CESQ 정의의 1K 확대, scale/threshold 튜닝, 50M 실험은 금지한다.
- 결과는 GLIM 소유권이나 대규모 scaling을 검증한 것이 아니라 body death gate다.
- 다음 후보는 시간축으로 오차를 이동시키지 않아야 한다.

## 근거

- `GLIM3_642_CESQ_IND_300STEP_20260823.json`
- `GLIM3_642_CESQ_CESQ_300STEP_20260823.json`
- `GLIM3_642_CAUSAL_ERROR_SHAPED_TERNARY_BODY_LOCAL.py`
