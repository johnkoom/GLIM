# 확률표와 미분표의 전역 변화 공유

PREPARED_NOT_RUN. lazy_tangent.py는 전체 문서 방향 미분의 대수적 참조 소스다. 모델 학습·자연 입력·품질 채점0. 과거 register 성능 실험의 재실행이 아니다.

바뀐 병목은 dense 방향 미분이 각 시각에 joint K² 상태를 훑는 부분이다. 기존 lazy forward의 대칭/반대칭 각 Layer P에 대해 방향 미분 D를 D=cP+B로 보관한다. P가 f배 변하면 D_next=fD+dfP이므로 c_next=c+df/f, P_next=fP, B_next=fB다. 개별 cell의 변화 delta와 미분 ddelta는 P에 delta, B에 ddelta−c·delta를 더한다. 전체 표를 방문하지 않고 전역 변화와 국소 행·열 변경을 공유한다.

f=0에서는 위 나눗셈이 불가능하다. 이때 P_next=0, D_next=df·P_old다. 이전 P Layer의 소유권을 residual로 옮기고 새 primal을0으로 시작한다. 이전 영향도를0으로 지워서는 안 된다. 특히 KEEP=SWAP일 때 반대칭 primal 배율이0이어도 해당 Write 계수의 미분은0이 아닐 수 있다. 이 소유권 이동은 논리적 참조 공유이며 Python에서 이전 residual 객체를 폐기하는 비용까지 O(1)이라고 주장하지 않는다.

관측 posterior의 Q/dQ는 두 Layer의 row/column 주변값에서 계산한다. EMPTY와 현재 값의 행·열만 primal/derivative patch를 만든다. LOAD도 현재 값의 행·열만 변경한다. 비한글의 LOAD는KEEP이고 Read의 확률은 부모다. 문서를 잘라 reset하지 않는다. 부모는 미분 대상과 독립이다. controller derivative는 합0, controller weights는 합1의 명시적 계약을 따른다.

대수적 변경 cell 방문은 한 방향당 O(K)/관측이다. 실제 rational 연산의 numerator/denominator 크기, 계수 c의 성장, 객체 폐기, 저장 O(K²), 전체 P방향 반복은 남는다. 이것을 실측 O(K)시간 또는 자연 학습 가능성으로 승격하지 않는다. float로 바꾸면 큰 c와 residual 간 cancellation 문제가 있을 수 있다. 현재 Fraction 참조는 근사/pruning 없이 식을 검산할 준비물이다.

필요한 검산: 독립 dense rational primal/derivative와 모든 Q/dQ·joint cell·주변값을 비교한다. f=0/df!=0, 음수 반대칭 배율, EMPTY, 비한글, 새 값, 재등장, 혼합 Read/Write 방향을 포함한다. 실제 가변 GLIM bit 방향은 controller를 연결하는 별도 검산 범위다. 실행 계약/검산 결과는 아직 없다.

목표 연결은 A13 전체 방향 미분의 9.161e11 dense 상태 방문 병목이다. 이 공유 미분이 정확하고 전체 비용이 감당될 때만 자연 학습 후보로 돌아간다. 현재 Read의 단순 값 복사 한계와 GLIM 구조 효과의 미확인은 그대로다. 자모/정수에도 같은 계산이 가능하므로 범용 Credit 실행 부품이다.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 새 예측·구조·총비용 증거 없음.
