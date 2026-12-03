# GLIM4-01 live component binding circuit — 사전설계

## 발명점

Transformer가 벡터끼리 attention을 거는 자리에, GLIM은 **지금 흘러 들어온 component prefix**와 앞 음절의 component 경로를 즉석에서 직접 묶는다.

- 현재 생성 중인 초·중·종 payload에서 이미 공개된 앞 8비트와 valid 8비트를 유지한다.
- 초성일 때 `직전 종성/직전 초성`, 중성일 때 `직전 중성/두 칸 전 중성`, 종성일 때 `직전 종성/현재 초성`과 depth 1..8 prefix-equality gate를 각각 만든다.
- 미래 target 비트는 절대 보지 않는다.
- comparator는 current-prefix 16비트까지 포함한다. full만 binding gate 16비트를 받으므로 관계 연산의 순효과가 분리된다.
- shift/mask/equality만 쓰며 임베딩·토큰 주소·attention은 없다.

## 봉인 시험

- base 500K, residual 500K, phase 학습 200K.
- calibration `[1.125M:1.1375M]`, test `[1.1375M:1.1875M]` 50K.
- TRUE/SHUFFLE/TOKEN 동일 회로와 용량.

## 통과문

TRUE base 개선 ≥0.20 BPC, binding 순개선 ≥0.02, binding phase-shuffle 95% CI>0, SHUFFLE/TOKEN 격차 각각 ≥0.10, target leakage 0, finite를 모두 만족해야 한다.
