# GLIM4-01 Persistent Resonance Track 10M 사전설계

- 2,048-bit 단일시점 공명은 local 대비 `0.028997 BPC`만 남아 봉인문 `0.05`에 실패했다. 매 비트마다 후보 위치를 새로 고르는 흔들림이 원인 가설이다.
- 새 구조는 과거 위치 자체가 아니라 **현재와 과거 사이의 거리(offset)** 를 후보로 둔다. 선택된 offset은 다음 비트에서도 한 칸씩 같이 전진한다.
- 평균 GLIM 실행어 길이 `31.56 bits`에 맞춰 최근 32개 결정에서 같은 offset의 32-bit binary key XNOR를 누적한다. 한 비트 우연 일치가 아니라 한 실행어 동안 계속 맞은 궤적만 hard top-4로 남긴다.
- 값은 살아남은 과거 포인터의 다음 raw bit다. forward는 phase-parsed binary convolution, XNOR/popcount, 고정 offset 이동, hard top-k, 정수 부호 vote뿐이다. token ID, embedding, dense token vector, Transformer, 외부 모델은 없다.
- 64-bit local floor, 32-bit key, 2,048-bit ring, top-4, channel128, 5M base + 5M circuit, 5,000 steps와 저장량은 유지한다. similarity threshold 숫자 재튜닝은 하지 않는다.
- fresh calibration `val[887,500:900,000]`, test `val[900,000:950,000]`; 같은 split의 cache-off local을 독립 학습한다.
- 1차 통과문: base 대비 `>=0.10 BPC`, local 대비 장거리 순효과 `>=0.05 BPC`, residual weight와 cache gain 양수, finite. 통과 전 SHUFFLE/TOKEN·40M·100M 주장은 금지한다.

