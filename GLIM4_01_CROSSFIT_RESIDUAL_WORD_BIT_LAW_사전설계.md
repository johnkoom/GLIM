# GLIM4-01C5X Cross-Fit Residual Word-Bit Law 사전설계

C5는 base tree를 train 75%만 써서 100k BPC가 7.03104로 무너졌다. 잔차 가설과 base
용량 손실이 섞였으므로 한 번의 구조적 재시험만 허용한다.

- 최종 JOINT·NEAR base는 train 100%로 학습한다.
- residual target은 train을 반으로 나눠 반대편에서 학습한 base의 out-of-fold 예측으로
  전 구간 `y-p`, `p(1-p)`를 만든다.
- WORD·FAR residual tree는 이 OOF 오차 전부로 학습한다.
- 최종 base count는 calibration 전체, base weight와 residual weight는 각각 봉인된
  calibration 꼬리 구간에서 고른다. test는 봉인한다.

matched C4를 못 이기거나 residual 제거 CI95가 0을 걸치면 residual 계열을 닫고 추가
fold·비율·regularization 조정은 하지 않는다.
