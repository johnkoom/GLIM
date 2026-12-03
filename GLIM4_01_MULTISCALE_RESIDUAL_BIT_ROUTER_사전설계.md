# GLIM4-01 Multiscale Residual Bit Router 사전설계

residual bit boost는 TRUE `+0.126686 BPC`, raw-bit 순열 손실 `+0.201979`로 실제 GLIM bit
법칙을 확인했다. 하지만 128주소 중 먼 주소가 19개뿐이라 `char_back>=4` 순열 CI가 0을
걸쳤고 TOKEN margin은 `0.066149`였다. 근거리 법칙과 먼 법칙을 한 tree에서 경쟁시킨
구조가 병목이다.

새 진단은 기존 128주소 full lane을 그대로 보존하고, train에서 이미 선택된 먼 주소 중
상위 64개를 별도 FAR lane에 고정한다. 두 lane은 같은 order64 base residual을 독립 학습한다.
최종 log-odds는 `base + a*(full-base) + b*(far-base)`이며 calibration-only 고정 격자
`a=[0,.5,.75,1]`, `b=[0,.25,.5,.75,1]`을 쓴다.

TRUE/SHUFFLE/TOKEN은 동일 주소·node budget·tree 계약을 쓴다. 통과선은 TRUE gain
`>=0.10 BPC`, FAR weight>0, FAR 제거 손실과 far-bit node순열 CI95 양수,
SHUFFLE/TOKEN margin 각각 `>=0.10`이다. 통과 전 정수 재구현·규모확대·4-02는 금지한다.

