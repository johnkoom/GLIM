# GLIM4-01 Successor-Supervised Bit Metric 사전설계

equal-weight cross-frame XNOR branch는 alpha 0으로 실패했다. 새 metric은 train-only로
각 context bit의 다음 GLIM64 bit 예측력을 직접 잰다.

`w_j = RMS_k Pearson(context_bit_j, successor_bit_k)`

weight는 평균 1로만 정규화하고 clip·튜닝하지 않는다. exact successor floor는 기존
5.7010 BPC로 고정한다. structural branch는 같은 현재 frame을 전부 제외한 뒤
`sum_j w_j * XNOR(q_j,k_j)` top-64 successor를 읽는다.

TRUE/TOKEN은 각자 동일 공식으로 weight를 학습한다. gate는 floor 대비 TRUE +0.15 BPC,
TOKEN-TRUE +0.15 BPC, paired CI 양수, alpha 양수다. 실패 시 단일-bit 가중 Hamming metric을
닫고 고차 bit 관계 metric으로 넘어간다.
