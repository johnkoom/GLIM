# 필드 반복 증거 선택기와 원문 lifecycle 연결 검사

변경: 같은 skeleton 전체 비교에서 cross-chunk typed equality 위치가 같고 실제 값은 다른 과거 완료 사례만 비교한다. GLIM 필드 관계를 비교 이전에도 사용한다. 원문 posterior/규칙/정렬/경계는 이전 것을 그대로 재사용한다.

질문: 모양만 비슷한 음성은 빼고 값이 다른 반복관계 양성은 유지하며, 과거 사례만 사용해 원문 bank에 규칙을 등록하는가. 동일값 사례를 버리는 손실도 명시적으로 검사한다. 단순 cap 증대 실험이 아니다.

고정 원문 가 다 공백, 기 디 공백, 구 두 마 공백. 음성 기 두 공백 및 동일값 가 다 공백. 미래 변경 마지막 마→라. native/JAMO와 기존 skeleton selector를 대조한다. 자연자료0/optimizer0, 새구간의 의미 역할·독립 일반화 검증 아님. 자연 품질 기준 없음.

CPU child1,30초,128MiB,artifact8MiB, 자동재시도0. 사례256,posting8192,길이32,후보8,비교4096,bank16,최적경로64. 퇴출자료1개 용량의 별도 고정 검산 포함. START/RUN/WATCH/TRACE/SELECTIONS/RESULT 보존. cap이면INCONCLUSIVE. 코드/codec hash 시작 전 고정. 새 자연실험·B채점·GPU·유료·봉인해제0.

필수 판별: 음성 제외, 양성 유지, 동일값 제외의 손실, 문서제외, eviction posting 일치, native/JAMO 선택/모든 예측 동치, 실제 미래 변경 이전 trace 불변, 기존 selector와 비교쌍 수/은행 크기. PASS는 작은 연결만 뜻한다. 다음은 강한 동결 R/FIXED 및 자연 후보 지원 계약으로 이동할지를 판단한다. 같은 fixture 확장·prior 수리 없음.

단계①100%(4/4),②83%(5/6),③~⑥0%·대기.
