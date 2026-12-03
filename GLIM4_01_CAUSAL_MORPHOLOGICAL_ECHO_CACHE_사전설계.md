# GLIM4-01 Causal Morphological Echo Cache 사전설계

편집파동과 canonical-gated 파동은 모두 대조군까지 거의 전부 켜져 범용 복사기로 끝났다.
새 구조는 모든 bit offset을 훑지 않고, GLIM으로 읽은 **직전 단어 경로**가 과거에 만든
후속 bitstream만 희소하게 다시 연다.

- exact rail: 직전 단어의 완전한 GLIM bit-path가 같은 최근 기록의 후속 단어를 읽는다.
- canonical rail: exact 문맥은 제외하고, 직전 단어 끝 1/2/3글자의 `초+중`, `중+종`,
  `초+종` 부분 bit-path 중 둘 이상이 같은 기록만 읽는다.
- 현재 단어에서 이미 공개된 prefix와 맞는 후속 경로만 hard top-4로 남긴다.
- exact 후보가 2개 이상이면 exact rail, 아니면 canonical rail을 쓰는 고정 fallback이다.
- 최근 4,096개 단어쌍, key당 최대 8조회, 최대 9개 canonical key만 유지한다.

이는 학습 corpus의 단어표를 키우는 방식이 아니라 실행 중 최근 문맥에만 존재하는 bounded
echo cache다. 주소와 값은 모두 GLIM bit-path이고, 연산은 prefix equality, shift, count,
top-k뿐이다. 단어 ID, embedding, hidden vector, Transformer, 외부 모델은 없다.

- order64 base train 10M, calibration `val[1.1M:1.2M]`, test `val[1.2M:1.4M]`.
- 각 구간 앞 100K 글자는 cache warmup이며 점수에 넣지 않는다.
- TRUE/SHUFFLE/TOKEN은 같은 codeword 멀티셋, 4,096 records, 조회 상한, alpha를 쓴다.
- 통과: TRUE 총 gain `>=0.10 BPC`, canonical fallback이 exact-only에 `>=0.02`,
  TRUE gain이 SHUFFLE보다 `>=0.01`, TOKEN보다 `>=0.02`, source gap 64bit 이상,
  controls moved/pair multiset/finite 통과.
- 통과하면 40M 동일 구조를 열고, 실패하면 cache 크기나 support 문턱을 튜닝하지 않는다.

