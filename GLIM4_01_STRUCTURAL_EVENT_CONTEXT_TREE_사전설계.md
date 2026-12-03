# GLIM4-01 Structural Event Context Tree 사전설계

## 닫힌 실패축

exact word-path는 10M 표준 대조를 통과했지만 40M에서 gain `0.060187`,
SHUFFLE margin `0.085655`, TRUE trie `510.19 MiB`, TOKEN overflow로 탈락했다.
단어마다 새 경로를 만드는 저장법은 100M으로 보내지 않는다.

## 새 알고리즘

order64 GLIM bitflow 바닥은 고정한다. 각 가변 GLIM 실행어를 토큰 벡터로 바꾸지 않고
`초성 bit event -> 중성 bit event -> 종성 bit event`로 계속 실행한다. 최근 event의
다항식 64-bit 상태를 `3/12/48/192 event` 네 horizon에서 유지한다. 이는 대략
직전 1/4/16/64글자 주소다.

각 주소는 다음 초·중·종 event의 정수 횟수를 센다. 완성 글자의 구조 점수는
`P(초|history) * P(중|history,초) * P(종|history,초,중)`이다. 문맥 총횟수 8 이상인
가장 긴 horizon 하나만 켜고, train global component prior로 8회 smoothing한다.
base joint logit에는 구조 확률과 prior의 log-ratio만 더한다. 따라서 증거가 없는 주소는
정확히 0 residual이다.

저장은 한 번 나온 주소를 Bloom 장부에만 적고 두 번째부터 exact open-address count에
승격한다. 10M은 pair `2^24` + Bloom `2^28 bit`, 40M 이상은 pair `2^25` + Bloom
`2^29 bit`로 고정한다. 희귀 문맥 수에 비례해 trie가 계속 커지지 않는다.

## 대조와 문

- TRUE, 빈도대 SHUFFLE, TOKEN은 같은 codeword multiset, event 수, horizon, table,
  smoothing, alpha `[0,.125,.25,.5,.75,1]`를 쓴다.
- far-held-out 앞 100K exact 512 positions에서 alpha를 고르고 다음 200K 1,024 positions를
  판정한다.
- 10M/40M gate: base 대비 gain `>=0.10 BPC`, SHUFFLE/TOKEN margin 각각 `>=0.10`,
  OOV sample 64개 이상이면 두 OOV margin도 `>=0.10`.
- normalization `<=1e-9`, exact table drop `<0.10`, incremental bytes `<=512 MiB`,
  세 arm allocation 동일, pair multiset/finite를 요구한다.
- 10M 통과 전 40M 금지, 40M 통과 전 100M·완성 모델·GLIM4-02 승격 금지다.

