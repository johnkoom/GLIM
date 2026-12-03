# GLIM4-01 morpheme seam-flow induction — 사전설계

## 발명점

글자 ID가 아니라, 연속 음절 사이에서 실제로 흐르는 GLIM 모양을 주소로 쓴다.

- 한 seam은 `현재 중성 방향 label 6비트 + 이전 종성/현재 초성 공통-prefix 깊이 2비트 + 종성 존재 1비트 + 현재 초성 앞 3비트`의 12비트다.
- 최근 seam 1/2/3/4개가 같은 과거 위치를 64글자 안에서 찾는다.
- 정확한 이전 두 글자 쌍은 제외하고, 후보 다음 글자가 현재 생성 prefix와 맞을 때만 다음 비트를 투표한다.
- local canonical-address 회로와 query seam 48비트는 comparator에 넣고, induction 투표 20값의 순효과만 판정한다.
- 연산은 shift/mask/equality/count뿐이다. 임베딩·토큰 주소·attention은 없다.

## 봉인 시험

- base 500K, residual 500K, phase 학습 200K.
- calibration `[1.0625M:1.075M]`, test `[1.075M:1.125M]` 50K.
- TRUE/SHUFFLE/TOKEN 동일 용량·동일 64글자 조회.

## 통과문

TRUE base 개선 ≥0.15, seam induction 순개선 ≥0.01, seam 투표 phase-shuffle 95% CI>0, SHUFFLE/TOKEN 격차 각각 ≥0.10, source는 raw order64 밖, exact pair 제외, finite를 모두 만족해야 한다.
