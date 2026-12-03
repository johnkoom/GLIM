# GLIM4-01 -> 02 Bit Tape Boolean Router 사전설계

죽은 Boolean recurrence와 달리 기억을 학습하지 않는다. 최근 128 bit를 손실 없이 tape에
보존하고, raw tape와 dyadic XOR 관계 tape를 두 층 XNOR-threshold 회로가 읽는다.

- forward weight/activation: `-1/+1`
- 연산: XNOR-popcount, threshold, 최종 binary readout scale/bias
- 학습: binary forward + shadow-weight STE
- 합성 gate: COPY32, XOR7_31, MAJORITY64 unseen accuracy 각각 `>=0.98`

통과하면 같은 회로에 실제 GLIM raw tape, 경계정렬 bit, 인접 XOR lane을 넣어 100K
choice-bit 모델을 만든다. 실패하면 자연어 실행 없이 폐기한다.
