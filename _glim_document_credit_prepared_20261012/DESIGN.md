# 전체 문서 Credit의 순방향 영향도

PREPARED_NOT_RUN. 새 학습·자료·예측 품질 채점0. 기존 register 학습의 봉인을 재개하지 않는다.

변경 메커니즘은 과거 모든 frame을 보관한 backward에서 현재 상태별 확률 b와 한 계수 방향의 영향도 db만 보관하는 forward differentiation이다. 예측 Q=sum(bE), dQ=sum(dbE+b dE), 관측 posterior c=bE/Q, dc=(dbE+b dE)/Q-c dQ/Q, 다음 상태의 dc*pi+c*dpi를 action별로 합한다. 전체 문서 손실 미분은 -sum(dQ/Q)/ln2다. 이는 일반 순방향 미분이며 새 GLIM 고유 원리라고 주장하지 않는다.

미래 target은 앞선 온라인 예측에 들어가지 않는다. 앞선 파라미터의 영향도가 상태에 남아 이후 오차의 미분에 기여한다. 문서를 길이8 조각으로 잘라 reset하지 않는다. cap에 도달하면 결과를 성공으로 반환하지 않고 오류로 종료한다. 부모는 미분 대상과 독립인 동결 분포다. 같은 다음 상태로 합쳐지는 action도 확률과 derivative를 합한다. 한 계수 방향 또는 여러 계수의 고정 방향 조합에 적용할 수 있다.

저장 비용: K개의 가능한 슬롯 값일 때 두 상태표는 O(K²), 원문 prefix는 O(T)다. 기존 모든 frame O(T*K²)를 보관하지 않는다. 코드의 prefix tuple 복사는 별도 비용이며 실제 시간 O(T²) 부담이 추가될 수 있다. 한 방향 시간은 O(T*K²) 상태 연산이다. P개 계수의 전체 gradient를 한 방향씩 구하면 P번 문서 순회가 필요하다. 모두 동시에 보관하면 O(P*K²) sensitivity 저장이 필요하다. 이 교환을 숨기지 않는다. 현재 controller는 P=1141이다. 자연 문서 학습의 경제성이 해결됐다고 주장하지 않는다.

tangent.py는 별도의 point/Han_mass callback을 사용한다. parent_at은 현재 target의 점확률을 평가할 수 있지만 parent의 조건과 Read는 prefix만 사용해야 한다. Write는 관측 이후 현재 target을 읽는다. 코드의 event_cap1024/state_cap4096은 준비 인터페이스의 STOP이며 실행 자원 승인 또는 자연 적용 증거가 아니다. float sensitivity의 질량 오차를 검사하고 clipping/pruning은 하지 않는다.

후속 부품 검증은 같은 동결 controller·부모에서 기존 backward gradient, 직접 중앙차분, 전체 NLL을 대조해야 한다. 기존8관측보다 긴 문서도 포함하되 품질 성과가 아닌 Credit 검산으로 구분한다. 실제 GLIM 구조의 공유 관계 학습 여부는 별도 자연 문서·구조 대조가 필요하다. 새 실행 계약은 아직 없다.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 구현 준비와 전체 목표 성과를 구분한다.
