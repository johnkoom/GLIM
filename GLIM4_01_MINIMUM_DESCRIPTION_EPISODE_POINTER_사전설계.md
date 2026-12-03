# GLIM4-01 Minimum-Description Episode Pointer 사전설계

구조 episode pointer는 TRUE `+0.131916 BPC`, canonical rail `+0.047673`을 얻었지만
SHUFFLE/TOKEN도 같은 폭으로 좋아졌다. 9개 주소에서 수십 후보를 열고 8bit 검증으로
정답을 찾으면서, 구조주소가 아니라 범용 brute-force LSH가 된 것이 원인이다.

새 판은 word boundary마다 canonical pointer를 **하나만** 연다. 끝 1/2/3글자의 세 부분
경로 중 exact가 아닌 서로 다른 문맥을 2개 이상 담으면서 후보 수가 가장 작은 bucket을
고르고, 동률이면 더 긴 suffix를 고른다. 그 bucket의 가장 최근 위치 하나만 8bit 검증 후
episode pointer로 승격한다. exact rail과 persistent bit 검증은 그대로 두되 canonical
주소의 후보 폭증을 구조적으로 금지한다.

- canonical 조회 9개, 신규 pointer 최대 1/word, 최근 262,144bit와 4,096 anchors.
- base train 10M, calibration `val[1.7M:1.8M]`, test `val[1.8M:2.0M]`, warmup 100K.
- TRUE/SHUFFLE/TOKEN 동일 저장·조회·alpha.
- 통과문은 structural episode pointer와 동일하다: 총 gain `>=0.10`, canonical unique
  `>=0.02`, gain margin SHUFFLE `>=0.01`/TOKEN `>=0.02`, 인과·용량·finite 통과.
- 실패하면 후보 수나 match 길이를 재튜닝하지 않는다.

