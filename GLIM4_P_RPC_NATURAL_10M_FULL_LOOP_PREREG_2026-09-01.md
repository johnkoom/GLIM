# GLIM4-P/RPC 자연 10M full-loop 사전등록

날짜: 2026-09-01  
판정: `READY_TO_RUN__GOAL_LOCKED_TO_100_PERCENT`

## 고정 근거

- 1M full-loop 구현 검사: PASS
- 1M relation 개선: `+0.0842859381 BPC`
- 1M native-q GLIM 고유성: 가장 강한 matched 대조보다 `+0.1558416005 OOV BPC`
- 1M 저장량: SHUFFLE보다 작음, TOKEN보다 `5.16%` 큼
- packed relation smoke: original과 모든 word/unigram/d1/d2 배열 byte-exact
- packed builder code SHA-256: `69711a64ad043c5e026a483750569abdfe24bb6dd9a2317376fb610f18eb300e`
- packed smoke result SHA-256: `b0cc233004af7c2c238627f82a65ec1d1154758a54deece08f7cd13f2272c4be`

## 고정 입력과 알고리즘

- train: frozen cache 첫 `10,000,000` symbol
- train SHA-256: `55f52571d442c9e2bd61087e12e4a982613a1decc906d9a619cac493e3b7a0c7`
- validation: frozen `val[-200,000:]`
- validation SHA-256: `092f165149bacc6fa3cf4564df403e46446b90d508c42c7ae330c517cf32c39c`
- vocabulary: 같은 frozen 1,817 character
- relation: unigram+d1+d2 exact packed CSR, backoff mass `8`
- Read weight: 1M 고정 `a=0.47653364701522943`, `b=0.11786825462602575`
- relation arm: `U`, `D1_ARITH`, `D1_LOG`, `D1_D2_LOG`
- TRUE fallback: canonical GLIM code, table bits `25`, 8 CPU thread
- output: 같은 known/ESC adapter와 11,185 합법 문자 공동분포
- GPU: `0`

큰 규모 결과를 본 뒤 weight, backoff, table, validation, word 길이, relation lane을 바꾸지 않는다.

## 통과 조건

- 입력·코드·1M 근거 지문 exact
- character/word program 왕복 실패 `0`
- packed relation direct 대 2·3·5분할 exact
- q mass·adapter mass·직접경로 오차 `1e-10` 이하
- 네 relation arm 각각 200,000 symbol 전수 점수
- 전체·종류·역할 합계 오차 `1e-9 bits` 이하
- fixed-q 표현 likelihood 오차 `1e-12` 이하
- greedy·sampled 합법 출력률 `1`

correctness 통과 뒤:

- `U BPC - D1_D2_LOG BPC > 0`이면 `FULL_LOOP_10M_PASS__MATCHED_OWNERSHIP_PENDING`
- `<=0`이면 `FULL_LOOP_10M_RELATION_LOCAL_NEGATIVE__NO_MATCHED_RUN`
- 10M relation 양성일 때만 matched SHUFFLE/TOKEN/JAMO native-q를 다음 단계로 연다.

## 자원 중단선

- peak working set `1,610,612,736 B` 초과
- wall time `10,800 s` 초과
- artifact `1,073,741,824 B` 초과
- 중단 뒤 같은 코드 재실행이나 문턱 상향 없음

## 실행 명령

```powershell
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM4_P_RPC_NATURAL_10M_FULL_LOOP.py' `
  --cache 'D:\글림파일들\GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz' `
  --artifact-dir 'D:\글림파일들\GLIM4_P_RPC_NATURAL_10M_FULL_LOOP_ARTIFACTS_20260901' `
  --result 'D:\글림파일들\GLIM4_P_RPC_NATURAL_10M_FULL_LOOP_RESULT_20260901.json' `
  --threads 8 `
  --max-peak-working-set-bytes 1610612736 `
  --max-wall-seconds 10800 `
  --max-artifact-bytes 1073741824
```

생성 대상:

- `GLIM4_P_RPC_NATURAL_10M_FULL_LOOP.py`
- `GLIM4_P_RPC_NATURAL_10M_FULL_LOOP_ARTIFACTS_20260901\...`
- `GLIM4_P_RPC_NATURAL_10M_FULL_LOOP_RESULT_20260901.json`
- `GLIM4_P_RPC_NATURAL_10M_FULL_LOOP_VERDICT_2026-09-01.md`
