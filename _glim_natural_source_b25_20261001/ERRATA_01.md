# B25 참조 추출기의 null 처리 수정

2026-10-01. 본 실행 WATCH_01_run은 완료되었으나 WATCH_02_audit는 `form=null`을 문자열과 연결하려 하여 TypeError로 중단되었다. 본 추출기의 원래 처리 조건은 ijson `paragraph.item.form`의 string event만 보존하는 것이다. 참조 추출기를 같은 문자열 조건으로 수정한다. null 또는 누락 form을 빈 문자열로 삽입하거나 original_form으로 대체하지 않는다. 뜻이 다른 원문 필드로 바꾸지 않는다.

- 원래 감사 코드: `audit_01_original.py`, SHA256 `899d4f7c451e51227d64aefe3af69016c5f2c196c6d16efe69ac5ee573c115ed`.
- 원래 잠금: `SOURCE_LOCK_01_original.json`. 실패 로그와 본 RESULT/FIT 산출물은 보존한다.
- 수정은 감사 코드와 그 해시 잠금에만 적용한다. 원문 ZIP, 분할, 길이/작성자 할당량, 주소, 지원 관문, 본 코드/결과는 바꾸지 않는다.
- 모든 FIT 문서 및 채택 문서의 문자열/null/누락 form과 null 문단의 비어 있지 않은 original_form 개수를 별도로 센다. 예상 밖 비문자열 값이면 감사가 실패한다. CAL/TEST 원문은 진단하지 않는다.
- 따라서 B25가 감사하는 모집단은 채택된 문자열 form의 본문이다. null의 원래 의미와 전체 original_form 원문에 대한 완전성은 이 감사로 보증하지 않는다. 이 제약을 보고서에 명시한다.

계약의 form 보존 문장은 이 원래 구현의 문자열 조건으로 범위를 명확히 하며, 이미 얻은 수치를 바꾸는 사후 입력 변경은 아니다. 수정 전후 감사 해시와 본 결과/FIT 해시는 REPAIR_01.json에 기록한다.
