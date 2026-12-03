# GLIM4-01 confidence-gated dual-rail 40M 사전설계

- 10M 통과 알고리즘과 confidence `0.5`를 잠근 채 memory 20M + rail 20M으로만 키운다.
- 자원: 균등 선택 예제 800K, order64 table `2^26`, trie cap `50,000,001` nodes. 16GB RAM 안에서 동일 세 대조군을 순차 실행한다.
- 시험지: calibration `val[262,500:275,000]`, test `val[275,000:325,000]`.
- 통과: 총 개선 >= 0.15 BPC, exact 고유 >= 0.10, canonical fallback 고유 >= 0.015, 두 rail shuffle CI 양수, SHUFFLE/TOKEN 마진 >= 0.08, drop < 0.01, overflow 0, finite.
- 실패하면 100M 금지. 통과하면 동일 구조의 100M 확인판만 허용한다.

