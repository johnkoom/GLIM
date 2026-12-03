# GLIM3-651 Frequency-Adaptive Structural Shrinkage 판정

## 결론

**FAIL — 전체 BPC 엔진 문턱 미달.**

- BASE `6.033586`, TRUE `6.025289`: utility `+0.008297 BPC`.
- TOKEN-TRUE `+0.006487`, SHUFFLE-TRUE `+0.001024`.
- 세 paired CI는 양수였지만 사전등록 `+0.030/+0.015/+0.015` 크기 문턱 미달.
- step0 logit 오차 0, 팔별 340,608 parameter 동일.

희귀 입력 구간에서는 TRUE가 BASE보다 낮았지만 128 test window 중 `count<100` 입력은
17 token뿐이라 전체 질량을 움직이지 못했다. alpha·pivot 튜닝과 3시드/4배는 금지한다.

648은 OOV 입력 전용 알고리즘으로 유지하며, 651을 전체 LM 승격 근거로 쓰지 않는다.

코드 SHA256: `995e8affaad5f2545c2e82e7042f35c51e6a099c90f27560e648e032bf94d198`.
