# 국소 reader 종료 경계 및 사례 선택의 제한된 검사

기존 초안 전체의 검사가 아니다. 원문 경계/EOS와 국소 종료를 분리하는 새 bridge 및 기존 사례 선택 코드만 검사한다. GLIM 병목은 발견한 필드 규칙이 원문 예측에서 국소 구간을 넘어 문서 종료를 잘못 강제하는 문제다.

입력은 사전 고정 가 다 / 기 디 완료 원문 두 개와 구 prefix, 비호환 prefix, 같은 문서 반복이다. 자연 raw read0, fit0, seed 탐색0, 새 자료/GPU/유료/봉인 해제0. 각 원문의 공백을 보존한다. 기존 codec/Rule/learn/Partition을 재사용한다. 양성 결과는 자연 품질 이득으로 승격하지 않는다.

CPU child1, wall30초, 최대 working set128MiB, artifact8MiB, 자동 재시작0. 원시 RUN/START/WATCH/RESULT 보존. 시작 전 코드 및 codec hash 고정. cap은 INCONCLUSIVE. 결과에 따라 경계 부품 보존 또는 구현 불일치 판정.

필수 검사: 국소 완료 시 base로 복귀하고 실제 문서 EOS 확률을 유지; 비호환 prefix 복귀; 전체 지지집합 혼합 정규화의 정확 대수; 같은 정보 JAMO 동치; TOKEN/결속제거가 다른 예측; 동일 equality mask 두 출력의 비율을 필드 관계가 바꿀 수 있음; 같은 문서 사례 비교 제외; 고정 완료 원문 두 개의 예상 비교쌍.

미검사: 가변 길이 정렬, 자연 관계 기회, 전체 bank에 따른 미래 정답 변경 불변, 전체 원문 likelihood Credit, 강한 자연 대조와 비용. 이 항목을 PASS라고 하지 않는다. 원문 예측 통합 후에도 자연 지원과 독립 평가 계약이 있어야 자연어 검증으로 이동한다.
