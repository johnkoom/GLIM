# GLIM4-01 Isolated Relation Residual 사전설계

adjacent XOR 관계는 100k causal delta +0.04007로 강했지만, raw와 같은 후보풀에 넣자
400k에서 relation split 1,920개가 raw 법칙을 밀어내 C5X보다 0.04038 악화했다.

이번 판은 C5X raw JOINT/NEAR base와 raw WORD/FAR residual을 그대로 보존한다. 인접
XOR/both-valid 관계는 별도 residual tree로만 학습하고 최종 legal-bit logit에서 세 번째
증거로 합친다. raw tree 후보선정에는 relation feature가 들어가지 않는다.

학습 target은 C5X와 같은 two-fold OOF base residual이다. calibration 꼬리에서
WORD/FAR/RELATION 세 weight를 함께 선택한다. 100k에서 C5X 6.860812를 이기고 relation
제거·셔플 CI95 하한이 모두 양수일 때만 규모곡선을 연다.
