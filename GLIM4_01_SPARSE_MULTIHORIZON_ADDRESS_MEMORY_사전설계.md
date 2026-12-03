# GLIM4-01 sparse multihorizon address memory — 사전설계

## 발명점

최근 64글자를 더 길게 훑지 않는다. GLIM 초·중·종의 canonical coarse label을 7개 부분주소로 삼아, 각 주소별 위치 장부에서 필요한 과거만 바로 꺼낸다.

- local 회로: 통과 재현된 64글자 canonical labeled-address 35값.
- extended 회로: 65–255, 256–1023, 1024–4096글자 세 구간.
- 각 구간·주소에서 가장 가까운 후보 4개만 조회한다. 최대 조회는 `7×3×4=84`로 고정이다.
- 정확한 이전 두 글자 쌍은 제외한다.
- 후보 다음 글자가 현재 생성 prefix와 맞을 때만 다음 실행 비트를 투표한다.
- 임베딩·토큰 ID 주소·attention·외부 모델은 없다. 장부 주소와 비교는 mask/shift/equality뿐이다.

## 봉인 시험

- base 500K, residual 500K, phase 학습 200K.
- 뒤의 미사용 train corpus `[1M:1.0125M]` calibration, `[1.0125M:1.0625M]` 50K test.
- comparator는 base + near128 + query label36 + local35다. extended 105값의 순증가를 분리한다.
- TRUE/SHUFFLE/TOKEN은 동일 장부 크기와 조회 상한을 쓴다.

## 통과문

TRUE base 개선 ≥0.15 BPC, extended 순개선 ≥0.02, extended phase-shuffle 95% CI>0, SHUFFLE/TOKEN 격차 각각 ≥0.10, 최소 source distance ≥65글자, exact-pair 제외, finite를 모두 만족해야 한다.
