# GLIM4-P/AIA-RAPI 1M CPU 단일실험 판정

작성일: 2026-08-29  
판정: `SEALED_FAIL_1M`

## 실행 무결성

- 사전등록된 1M train / 200K eval / suffix 3 / CPU 단일 실행 1회
- 외부 모델·언어 라벨·parser·embedding·GPU 호출: 모두 0
- train/eval 누출: 0
- 합법 GLIM 확률질량 최대 오차: 0
- packed/scalar replay mismatch: 0

## 나온 것

- data-defined closed pair: 7
- post-hoc로 실제 한국어 교대와 맞는 상위쌍: `를/을`, `는/은`, `가/이`
- unseen-stem E/D: 4,488 / 4,488
- raw-leaf necessity: 1.0
- composition mismatch: 0
- nonlocal proof mass: 85.10%
- 문서: 1,651

단, 나머지 `라는/다는`, `만/데`, `리고/이나`, `럼/던`은 allomorph라고 보기 어렵다. 따라서 `closed=7`은 의미관계 7개 발견이 아니라 현재 식별조건이 거짓쌍도 허용한다는 증거다.

## 실패 수치

| 관문 | 요구 | 실제 | 판정 |
|---|---:|---:|---|
| TRUE overall gain | >= +0.05 BPC | +0.000886 | FAIL |
| TRUE-SHUFFLE | >= +0.03 BPC | +0.0000207 | FAIL |
| TRUE-TOKEN | >= +0.03 BPC | +0.000470 | FAIL |
| TRUE-SHUFFLE bootstrap CI low | > 0 | -0.000136 | FAIL |
| TRUE-TOKEN bootstrap CI low | > 0 | +0.000212 | PASS |

TRUE는 TOKEN보다는 통계적으로 낫지만 효과가 요구치의 약 1/64이다. SHUFFLE과는 사실상 구별되지 않았다.

## 공학 수치

- 경과: 26.703초
- rule bytes: 22,858,896
- persistent index bytes: 94,774
- peak active ledger bytes: 80
- peak RAM: 결과값 0으로 기록되어 계측 실패. RAM 관문은 확인 불가다.

## 최종 결론

GLIM 종성 proper-part로 실제 교대쌍 일부를 raw corpus에서 찾는 데는 성공했다. 그러나 그 latent pair가 미래 legal choice를 예측하는 힘은 작고, SHUFFLE 소유권도 성립하지 않았다. Cycle107의 즉시중단 규칙에 따라 이 설정은 봉인하며 threshold·거리·seed·suffix 폭을 바꿔 재실험하지 않는다.

원본 결과: `glim4_p_aia_rapi_1m_results.json`
