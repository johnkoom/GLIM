# 전체 입력의 방향 미분 부품 검산

활성 GOAL의 작은 수학 부품 진단이며 register 학습 재개가 아니다. 기존 승인 후 동결된 FROZEN_MODELS.json을 FROZEN_INPUT으로 복사해 hash를 고정한다. 재학습·최적화·자연자료·품질 채점0.

check.py의 기존 코드4개·공백·EOS로 된5기호/17기호 입력2개, 미분 방향5개, 중앙차분 h=1e-5를 고정한다. bit14의 현재/이전 관측 좌표는 실제 가/각에서 변한다. combined 방향은 Read와 Write를 함께 바꾼다. 기존 backward 참조는 명시적 length_cap17/state_cap25로 이 수식만 검산하며 학습 또는 자연 성능 실험의 cap을 변경하지 않는다.

전체 NLL 차이<1e-10, 방향 미분 vs backward<1e-8, 중앙차분<1e-6, 적어도 하나의 bit14 방향 미분 크기>1e-6, truncation0을 요구한다. PASS는 고정 모델/입력의10방향 검산이다. 전체1141gradient·긴 자연 문서 안정성·품질·속도·GLIM 고유효과는 증명하지 않는다. ridge를 제외한 NLL 미분을 비교한다.

CPU child10초·peak128MiB·artifact1MiB·thread1·1회·재시작0. backward 참조20중앙차분+기본2회, tangent10회. source/입력hash와 START/WATCH/RESULT 보존. 불일치는 구현 오류, 상한은 증거 부족으로 종료한다. 성공 후 자연 학습이나 추가방향을 자동 실행하지 않는다.

목표 연결은 문서를 자르지 않고 과거 기억 선택의 영향도를 이후 오차까지 전달하는 정확성이다. 한 방향 저장 감소와 전체 계수 비용 교환은 DESIGN을 따른다. 품질/자연 관계 연구로 돌아갈 조건은 전체 문서의 실행 가능한 비용 계약과 구조 대조다.

①100%(4/4),②83%(5/6),③~⑥0%·대기.
