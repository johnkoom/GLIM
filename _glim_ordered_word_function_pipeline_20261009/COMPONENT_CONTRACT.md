# 실행기 연결 전 작은 CPU 검산

실행 질문: 준비된 어절 함수 합성·normalized ADDITIVE 기울기·zero-head 기준 일치와 문서 출처/동결 순서 경계가 구현대로 작동하는가?

GLIM 비트는 네 Boolean 함수를 선택하고 작은 정수 합성으로 어절 작용을 만든다. 이 검산은 그 수식과 관계 효과 판별에 필요한 출력 대조의 구현 오류를 먼저 걸러낸다. 통과하면 현재 후보를 유지해 원문 독립 감사와 실제 실행 계약을 완성한다. 불일치하면 자연어 학습 전에 해당 구현을 수정한다. 무이득이나 GLIM 독점성을 판정하는 검산이 아니다.

입력은4개의 abstract truth-table 기호와4개의 abstract C-output event다. 함수16조합·64결합법칙·길이0~5의1365어절, C19 출력126계수의 finite difference를 검사한다. SOURCE/CONTEXT group3 기준과 C18 기준, zero-head/VALID_CONST 동치와 abstract Han mass를 확인한다. 문서 출처 검사에는 등록 문서 ID만 사용하며 원문·target·기존 parent parameter는 읽지 않는다. guard는 메모리상의 고정 artifact로 정상 순서, B 조기 개방, A 통계의 CONF 사용, freeze 후 변조 거부를 확인한다.

변경된 검산 소스·입력 fixture는 먼저 해시로 고정한다. 어절 accumulator·probability·gradient·phase enforcement를 고정한다. corpus parse, 자연어 학습, scipy 최적화, 부모 재fit, 새 자료, GPU, 외부 모델은0이다. numpy는 작은 기울기 검산에서만 import한다.

CPU child wall10초, watchdog 포함 전체15초, parent+child sampled working set128MiB, 출력2MiB, child1회, 자동 재실행 없음. 0.05초 주기 메모리 샘플은 순간 peak 보장이 아니다. wall cap/계측 실패는 INCONCLUSIVE로 보존한다. 실패하면 이번 예산은 끝나며 결과만으로 다른 실행을 허용하지 않는다.

기준: checker assert 모두 통과. 기울기 최대오차<2e-8, zero-head/abstract 질량오차<1e-13. 검산이 성공해도 단계②는83%(5/6)다. 아직 전체 원문 분포·미노출 문서·GLIM 구조 우위·LM 총비용·Transformer 우위를 입증하지 않는다.
