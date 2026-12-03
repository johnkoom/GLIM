# GLIM4-01 Boolean relation-attention kernel — 사전설계

## 발명점

과거 글자를 벡터로 바꾸지 않는다. 현재 두 글자와 과거 두 글자의 GLIM component label을 **비트별로 직접 비교**하고, 어떤 equality 조합에서 과거 successor bit가 믿을 만한지를 phase별 Boolean forest가 배운다.

- query/candidate 각각 초·중·종 6개 component label을 같은 역할끼리 비교한다.
- 입력은 equality 36비트, whole-label equality 6비트, candidate successor bit 1비트, 거리대 3비트뿐이다.
- 글자 ID, query label 값 자체, embedding, hidden vector는 kernel에 없다.
- 최근 64글자 중 prefix가 맞는 후보 최대 8개만 본다. 정확한 이전 두 글자 쌍은 제외한다.
- kernel 학습 250K와 최종 phase 회로 학습 250K를 분리해 자기답안 누출을 막는다.
- 최종 회로는 kernel의 후보별 log-odds를 6개 정수/스칼라 통계로 모아 기존 canonical local 회로에 붙인다.

## 봉인 시험

- raw base 500K, kernel 250K, final circuit 250K.
- kernel pair 최대 600K, final choice event 최대 200K.
- calibration `[1.1875M:1.2M]`, test `[1.2M:1.25M]` 50K.
- TRUE/SHUFFLE/TOKEN은 자기 arm에서 같은 용량으로 kernel을 학습한다.

## 통과문

TRUE base 개선 ≥0.20 BPC, relation kernel 순개선 ≥0.02, kernel phase-shuffle 95% CI>0, SHUFFLE/TOKEN 격차 각각 ≥0.10, source raw order64 밖, exact pair 제외, split disjoint, finite를 모두 만족해야 한다.
