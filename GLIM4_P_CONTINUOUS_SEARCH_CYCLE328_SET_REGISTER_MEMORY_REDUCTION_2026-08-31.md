# GLIM4-P Continuous Search Cycle 328

## 판정

`NO_NEW_HYPOTHESIS__SET_REGISTERS_ARE_EXACT_MEMBERSHIP_POSTINGS_NOT_QUERY_VALUE_BIRTH`

## 조사 대상

- Register Set Automata / Set Automata의 비벡터 집합 기억
- 원자료의 값을 집합 레지스터에 추가하고, 현재 입력값의 소속 여부를 검사하는 방식
- GLIM 비트 proper-part를 데이터값으로 직접 사용하는 경우

## 먹히는 부분

1. 벡터 없이 정확한 동일성·소속 여부를 기억할 수 있다.
2. add-only 집합은 합집합으로 단조 합성할 수 있다.
3. `M0`, `M1`에 관측 키를 나눠 넣으면 다음 비트의 존재 여부는 정확히 기록된다.

## GLIM-P 핵심엔진이 되지 못하는 이유

1. 읽을 때 이미 정확한 조회값이 주어져야 한다. 원문에서 source와 query가 공유할 주소를 스스로 발명하지 않는다.
2. 빈도·확률을 보존하려면 키별 계수가 필요하다. 임의 값을 연결하려면 값마다 집합을 만들거나 key-value 지도를 둬야 하므로 장부로 환원된다.
3. `clear`, 순서, 갱신 이력이 들어가면 구간 `Compose`는 단순 합집합이 아니라 입력 상태 변환기 또는 사건 로그를 요구한다.
4. 일반 Set Automata의 강한 표현력은 학습·결정 가능성을 공짜로 주지 않는다. 결정 가능한 제한형은 외부에서 공급된 규칙·대수 구조에 기대게 된다.
5. 완전 GLIM 코드값의 동일성은 토큰 ID로도 모사 가능하다. proper-part 소속 검사는 국소 형태 규칙에는 유효하지만, 비국소 의미 경로를 만드는 새 법칙은 아니다.

## 계약 감사

| 항목 | 판정 |
|---|---|
| State | 집합 레지스터로 명시 가능 |
| Write | add/clear로 명시 가능 |
| Compose | add-only만 정확; 일반 갱신은 로그/변환기 필요 |
| Read | 주어진 값의 membership은 정확 |
| Credit | 다음 비트 오차로 어느 주소 규칙을 만들지 미정 |
| LegalOutput | GLIM-C로 제한 가능하나 예측 법칙은 아님 |

## 기존 실패군과의 관계

- 정확한 조회키가 있으면 BISR posting bitset 또는 외장 빈도장부와 동형이다.
- 조회키가 없으면 Cycle 324의 selector/route-birth 공백이 그대로 남는다.
- 따라서 새 예측기관이 아니라 정확한 저장 부품이다.

## 실행 판정

- 코드: 금지
- 학습: 금지
- CPU/GPU 실험: 금지
- 이유: `Credit`과 raw GLIM-owned query route가 닫히지 않아 사전등록 가능 후보가 아니다.

