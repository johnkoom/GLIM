# GLIM4-P/BISR 입력 계약 봉인 판정

작성일: 2026-08-31  
판정: `SEALED_FAIL_INPUT_CONTRACT`

## 확인된 사실

- 사전등록 Cycle323은 input/integrity gate 하나라도 실패하면 BISR 계열을 닫도록 규정했다.
- 실제 캐시 member는 `train.npy`, `val.npy`, `chars.npy`뿐이다.
- exact train/eval document boundary 배열은 없다.
- 2026-08-30 진입 결과는 `BLOCKED_INPUT_CONTRACT`였다.
- route 탐색, 학습, 평가, GPU 실행은 모두 0회였다.

## 깨진 필요조건

`document-local causal time`, document 내부 `SOURCE_DERANGE`, document bootstrap을
검증하려면 원문과 정렬된 exact document boundary가 필요하다. 현재 평탄화된 문자 캐시는
그 정보를 보존하지 않았다. 줄바꿈을 문서 경계로 간주하는 것은 exact 복원이 아니다.

## 재실행 금지선

- 줄바꿈·고정 길이·문장부호로 경계를 추정해 같은 BISR를 실행하지 않는다.
- 경계 배열을 새로 붙인 뒤 route 수, literal 수, offset, threshold, seed만 바꿔 재시험하지 않는다.
- 새 코퍼스로 바꾼 결과를 Cycle323의 1M 결과로 대체하지 않는다.

## 다음 연구에 남기는 조건

새 후보는 `READY_FOR_APPROVAL` 전에 실제 입력 스키마가 모든 인과 절제와 bootstrap 단위를
보존하는지 먼저 증명해야 한다. BISR를 다시 여는 것이 아니라, 이 실패 원인을 상태 대수나
검증 계약에서 비동형으로 제거한 새 가설만 허용한다.

