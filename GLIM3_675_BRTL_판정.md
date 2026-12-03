# GLIM3-675 Budget-Reallocated Triadic LM 판정

- 판정: `BUDGET_REALLOCATED_TRIADIC_FAIL`; 확대 금지.
- 전 팔 336,896 params, factor padding 87, step0 error `9.54e-7`, finite.
- TRUE는 TOKEN/SHUFFLE보다 `+0.74087/+0.43480 BPC` 우수했다.
- 그러나 dense BASE보다 `-0.43940 BPC`; 674의 격차 `-0.50503`을 일부만 줄였다.
- 병목은 몸통 예산이 아니라 모든 글자를 factor output으로 보내는 데 있다.

다음은 훈련 빈도 상위 90% 질량을 exact head에 남기고 꼬리만 GLIM 삼항으로 보내는
exact-normalized hybrid를 시험한다.

코드 SHA256: `7a299dc3618cc647b0ea4c95e41a649b4283f1059a476c1c0dce4d8b545ea67c`.
