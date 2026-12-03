# GLIM4-01 phase Boolean forest 10M — 사전설계

## 이유

canonical address 알고리즘은 1M fresh 50K에서 재현됐지만, 10M에서 고정 32×15 phase learner가 base 개선 0.104로 포화됐다. 주소를 바꾸지 않고 **주소 회로의 학습 용량만 데이터와 함께 키우는** 시험이다.

## 고정 회로

- canonical labeled-address 입력은 그대로다: base logit 1 + near raw 128 + query label 36 + local address 35.
- phase 63개 공유도 그대로다.
- 각 phase Boolean forest만 `64 stages, depth≤6, leaves≤31, min leaf 128, lr .05, L2 8`로 고정한다.
- phase 학습표본 800K, base 5M + residual 5M, table `2^25`.
- calibration `[10M:10.05M]`, test `[10.05M:10.15M]` 100K.
- TRUE가 base +0.15와 address 순효과 +0.02를 못 넘으면 controls를 돌리지 않고 즉시 폐기한다.

## 최종 통과문

TRUE base 개선 ≥0.15, address 순개선 ≥0.02, address shuffle CI>0, SHUFFLE/TOKEN 격차 각각 ≥0.10, hash drop<1%, finite를 모두 만족해야 한다. 통과 전에는 실행 모델/40M 금지다.
