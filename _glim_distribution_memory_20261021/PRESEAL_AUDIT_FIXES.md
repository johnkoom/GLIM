# 봉인 전 감사 보강

2026-10-21. 레드팀 지적으로 codec별 source/anchor/age/starts/positions/base 및 동일theta 전체예측확률 직접동치를 추가했다. raw scalar p0와 selector의 연결을 위해 base==p0[positions], 비적용구간 constant bits, 문서ID도 검사한다.

이 연결을 추가하면서 문서ID를 identity라는 필드에 저장하면 IDENTITY emission 배열과 이름이 충돌해 메타데이터가 덮어써지는 문제를 확인했다. 수치 예측 배열은 영향을 받지 않았지만 문서ID 보존이 잘못됐다. 문서 메타데이터를 document_id로 분리했다. 이전 CHECK_ARCHIVE·START/WATCH/stdout/stderr·합성파일을 BEFORE_DOCUMENT_ID로 보존하고 명시적ID 검사를 추가한 저장/복원 검산을 다시 통과했다. 두 검사 비용 모두 누적에 포함한다.

자연 봉인/START 이전의 일반 구현 수정이다. 종료된 값결속 판을 재실행하지 않았고 자연 성능 결과를 보고 변경하지 않았다. 아직 자연품질 증거는 없다.
