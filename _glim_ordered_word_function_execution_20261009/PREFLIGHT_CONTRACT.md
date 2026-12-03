# 새 연결 감사의 작은 합성 검산

실행 질문은 새 독립 oracle가 예측 전 Unicode·공백·EOS 상태와 함수·출력 수식을 production core와 일치하게 재현하는가다. 이 검산은 자연 실행 전에 감사자 자체의 구현 오류를 줄인다. 통과하면 원문 감사/중단장치 계약을 유지한다. 실패하면 새 원문 fit 전에 oracle를 수정한다.

입력은 사전 작성한 작은 Unicode fixture2개, 수작업 C19 counts/출력 계수, ordinal field를 그대로 채운 가짜58bit codec다. 실제 GLIM CODEC와 원문·기존 parent parameter는 읽지 않는다. TRUE/JAMO/SHUFFLE, 요약5개, projection5개를 비교한다. 실제 GLIM 형상·품질 우위 fixture가 아니다.

정상화된 수작업 parent의 unigram3count 폐쇄형 값과 부모 C19 vector의 정답 glyph 불변성을 검사한다. 완료 어절 순서·빈 어절·비한글 오염·EOS와 COUNT/ADDITIVE scalar 출력도 교차검산한다. 학습·최적화·후보 선택·코퍼스 파싱은0이다.

CPU child10초/전체15초, combined sampled working set128MiB, 출력2MiB, child1회, 자동 재시도 없음. 메모리0.05초 샘플은 순간 peak 보장이 아니다. 검사코드는 실행 전 해시로 고정한다. scope cap이나 계측 실패는 INCONCLUSIVE, 수치 불일치는 IMPLEMENTATION_MISMATCH다. 실제 자연어 실행 권한은 주지 않는다.

기준은 상태 전부 동일, 확률 log2오차<1e-11, parent 폐쇄형 오차<1e-13, C19vector의 target변경오차<1e-13이다. 단계②83%(5/6)는 유지한다.
