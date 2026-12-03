# GLIM4-P/CARO 1M CPU 단일실험 판정

작성일: 2026-08-29  
판정: `SEALED_FAIL_1M`

## 실행 무결성

- 사전등록된 frozen cache 위치 기준 train 1M / eval 200K / suffix 1..3 / support 32 / CPU 실행을 완료했다.
- 첫 시작은 search·fit·eval·결과 생성 전에 cache ID 수와 decoded 문자 수를 같다고 둔 입력 assertion에서 중단됐다. split을 cache 위치 기준으로 바로잡은 뒤 완료 실행은 1회다.
- 외부 모델·한국어 문자열·역할명·parser·gold schema·dense vector·attention·GPU 호출: 모두 0
- train/eval 누출: 0
- packed/scalar replay mismatch: 0
- 합법 GLIM 확률질량 최대 오차: 0
- 결과 JSON parse, gate/status, script/prereg hash 일치: PASS

## 실제로 나온 구조

- raw role 후보 14개, heldout 양쪽 형태가 닫힌 role certificate 13개
- 반복 prefix-insertion connector 후보 222개, heldout surface certificate 40개
- selection split에서 양의 content-vs-Z 신호를 낸 TRUE carry operator 12개
- ROLE_VALUE_SWAP 구조 정확도: 56/56
- CONNECTOR_SWAP 구조 정확도: 11/11
- completed-eojeol event Compose: 64개 segment, mismatch 0
- proof documents: 130

즉 `raw pair -> exact role cell -> connector carry/clear -> direct one-cell read` 실행사슬 자체는 만들어졌다. 그러나 connector 후보가 222개까지 생겨 raw insertion law만으로는 기능적 connector를 충분히 특정하지 못했다.

## 실패 수치

| 관문 | 요구 | 실제 | 판정 |
|---|---:|---:|---|
| nonlocal proof mass | >= 5% | 0.6561% | FAIL |
| TRUE overall gain | >= +0.05 BPC | -0.001561 | FAIL |
| TRUE-SHUFFLE | >= +0.03 BPC | -0.000472 | FAIL |
| TRUE-TOKEN | >= +0.03 BPC | -0.000008 | FAIL |
| TRUE-Z_ONLY | >= +0.03 BPC | -0.000361 | FAIL |
| TRUE-CLEAR | >= +0.03 BPC | -0.001561 | FAIL |
| CONTENT_CLEAR worsening | >= +0.03 BPC | -0.000361 | FAIL |
| ROLE_VALUE_SWAP worsening | >= +0.03 BPC | -0.000123 | FAIL |
| ownership bootstrap CI low | > 0 | 모두 불충족 | FAIL |

TRUE/SHUFFLE/TOKEN gain은 각각 `-0.001561 / -0.001089 / -0.001553 BPC`다. exact role value를 지우거나 전체 carry를 지우면 오히려 좋아졌다. 따라서 발견된 state는 보존·합성은 하지만 예측에 필요한 의미관계를 선택하지 못했다.

matched controls는 같은 최대 row/symbol capacity를 예약했고 실제 sparse 사용량은 arm별 occurrence 차이로 달랐다. 소유권 비교 하나에 의존하지 않아도 TRUE overall, proof mass, Z_ONLY/CLEAR/value intervention이 독립적으로 모두 실패한다.

## 공학 수치

- 경과: 25.093초
- peak RAM: 455,024,640 bytes
- rule bytes: 47,857
- persistent D bytes: TRUE 195,956 / SHUFFLE 73,272 / TOKEN 205,460
- peak F/K bytes: 64
- query latency: p50 48.3 us / p95 92.16 us

## 봉인 결론

CARO는 자연 raw 자료에서 formal state chain을 실행하는 데는 성공했지만, 그 exact carried value는 local GLIM-C보다 나빴고 Z_ONLY·CLEAR·SHUFFLE·TOKEN에도 소유권을 만들지 못했다. Cycle121 즉시중단 규칙대로 이 자연 CARO 설정은 봉인한다.

suffix 폭, support, role/connector 선택수, carry mask, row budget, seed를 바꾼 재실험은 금지한다. 이 판정은 GLIM-P 전체 불가능 증명이 아니라 `coda allomorph -> prefix-insertion connector -> exact role carry` 계열의 이번 사전등록을 닫는 판정이다.

원본 결과: `glim4_p_caro_1m_results.json`

## 산출물 해시

- code: `8109155caee5ed4a0f2d0af9f9eceaf01333688705a3c4ebcc3d92634e7ecdc0`
- result: `45376291576915d648c75ce56353d1b9e0dd5f9e38f1804cbef11626b1d5610b`
- preregistration: `5a743decab21c84876b5162ffd31d90b713553cb97a67285461e3a4b635d5172`
