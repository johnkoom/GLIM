# GLIM4-01 Structural Episode Pointer 사전설계

bounded 단어 echo cache는 TRUE canonical fallback이 대조군의 약 4~6배였지만 절대
`0.004320 BPC`뿐이었다. 한 단어가 끝날 때마다 맞은 과거 위치를 버려서, 구조주소가
찾은 반복 구간을 phrase 전체로 증폭하지 못한 것이 새 원인 가설이다.

새 구조는 직전 단어의 GLIM 경로로 과거 episode 시작점을 고른 뒤, 현재와 과거 bit가
계속 같을 동안 두 포인터를 함께 전진시킨다.

- exact anchor: 직전 단어의 완전한 GLIM bit-path가 같은 과거 후속 위치.
- canonical anchor: exact 문맥은 제외하고, 끝 1/2/3글자의 `초+중`, `중+종`, `초+종`
  부분 bit-path가 둘 이상 같은 과거 후속 위치.
- anchor 뒤 8bit가 실제로 연속 일치한 포인터만 예측을 시작한다.
- 살아 있는 포인터는 공백과 다음 단어를 포함한 실행 bitstream 전체를 계속 따라간다.
- longest-survival hard top-4가 다음 과거 bit를 투표한다. exact가 없을 때만 canonical을 쓴다.
- 최근 262,144bit, 4,096 word anchors, lane당 최대 32 pointer로 상태가 고정된다.

주소 선택은 GLIM 부분경로 equality, episode 검증은 raw bit equality와 pointer increment뿐이다.
임베딩·hidden vector·attention·외부 모델은 없다.

- order64 base train 10M, calibration `val[1.4M:1.5M]`, test `val[1.5M:1.7M]`.
- 각 구간 앞 100K 글자는 상태 warmup이며 점수에 넣지 않는다.
- TRUE/SHUFFLE/TOKEN 동일 저장량·조회량·alpha.
- 통과: TRUE 총 gain `>=0.10`, canonical pointer가 exact-only에 `>=0.02`, TRUE gain이
  SHUFFLE보다 `>=0.01`, TOKEN보다 `>=0.02`, canonical mature pointer와 64bit 밖 source가
  실제 활성, controls moved/pair multiset/finite 통과.
- 실패하면 match 길이·pointer 수 숫자튜닝 없이 축을 폐기한다.

