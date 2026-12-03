# GLIM4-01 Boosted Relation Laws 사전설계

완전 28-edge 그래프는 100k 6.828552로 인접 7-edge 6.828498을 이기지 못했다. 모델은
인접 XOR/both-valid로 고정한다.

현재 relation residual은 Newton tree 한 번만 학습한다. 이번 판은 같은 OOF base residual에
인접 relation tree를 학습한 뒤, 그 leaf correction을 1/2 적용하고 남은 residual로 다음
tree를 학습하는 과정을 정확히 4회 반복한다. raw C5X·relation model·calibration grid는
그대로다. 학습 알고리즘만 순차 법칙합성으로 바뀌므로 01이다.

100k에서 단일 relation 모델 6.828498을 이기고 relation 제거 CI95가 양수일 때만 곡선을
연다. round 수·learning rate 인접변형은 실행하지 않는다.
