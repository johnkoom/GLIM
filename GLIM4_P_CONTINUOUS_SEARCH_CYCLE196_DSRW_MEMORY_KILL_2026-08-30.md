# GLIM4-P 연속탐색 Cycle 196 — DSRW memory gate

날짜: 2026-08-30  
판정: `KILL_SPLIT_RAIL_SCALE__EXACT_BUT_MEMORY_GATE_FAIL`

binary target를 two rail in-place sort로 분해한 결과는 DSW와 배열 전부 exact이고 4.38초였다.
그러나 observed peak RSS `824.4MB`가 사전 0.60GiB gate를 실패해 10M을 실행하지 않는다.

학습기 direct exact Write의 1M 성립은 유지하지만, 현재 구현으로 scalable-memory 성공을 주장하지
않는다. 다음 탐색은 이 계열의 threshold 완화가 아니라 GLIM-P residual law로 돌아간다.
