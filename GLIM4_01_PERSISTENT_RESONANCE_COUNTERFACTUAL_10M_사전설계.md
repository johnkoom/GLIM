# GLIM4-01 Persistent Resonance Counterfactual 10M 사전설계

TRUE 지속 공명은 fresh 10M 시험에서 base 대비 `0.179387 BPC`, 같은 local 대비
`0.107009 BPC`를 개선해 내부 봉인문을 통과했다. 다음은 구조주소가 실제 한글 GLIM 배열
때문인지 반증한다.

- SHUFFLE: base 5M 빈도순 8개 구간 안에서 한글 code/length 쌍을 전부 교환한다.
- TOKEN: 전체 한글에서 같은 code/length 쌍을 전부 교환한다.
- 특수문자는 고정하며 code/length pair multiset, 32-bit track, 2,048-bit ring, hard top-4,
  channel128, 학습 bit 수, 조회 수와 파라미터 수는 TRUE와 동일하다.
- 각 arm은 resonance와 cache-off local을 같은 seed로 따로 학습한다. 비교값은 code 길이 배치
  차이를 제거하기 위해 `resonance BPC - matched local BPC`의 순효과다.
- 봉인문: TRUE 장거리 순효과가 SHUFFLE보다 `>=0.02 BPC`, TOKEN보다 `>=0.05 BPC` 크고,
  모든 arm의 mapping moved rate=1, pair multiset 동일, finite여야 한다.
- 실패하면 persistent track을 일반 반복복사기로 판정하고 40M 승격을 금지한다.

