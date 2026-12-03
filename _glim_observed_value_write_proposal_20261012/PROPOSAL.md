# 관측값 슬롯의 확률적 Write 학습 후보

상태: CANDIDATE_DESIGN_WITH_UNRESOLVED_LINEAGE_AUTHORIZATION. 새 발명/학습 성공/실행 승인 아님. 기존 register 계열의 제한을 해제하지 않는다. 자연 adapter는 아직 없다. forward/backward와 bounded 학습 최적화기의 소스는 준비됐으나 실행하지 않았다. controller·초기화·최적화0회인 첫 부품 검사는 CONTRACT.md를 따르며 아래 설계 당시 미정 사항보다 우선한다. 현재 Read의 표현 한계와 구조 검증 복귀 조건은 STRUCTURAL_BRIDGE.md를 따른다.

## 목표와 바뀌는 실패 메커니즘

최근 동일성 모델은 현재 어절 최근4음절의 동일성 서명만 입력으로 읽었으며 한글 내부 선택 이득은 R 대비0.379bit였다. 이 문서의 후보는 그 계수나 정규화를 수리하지 않는다. 시간에 따라 어떤 실제 관측값을 보존/교체/교환할지를 학습 상태로 둔다. 기대 LM 이점은 개체 값을 서로 합치지 않고 같은 저장·조회 절차를 다른 관측값에 재사용하여 먼 후속을 예측하는 것이다.

가까운 구현: B12는 제공된 역할 표지를 register에 기록했다. B79는 원문 과거 배열에서 program×source의 선택을 학습했다. 9/19 raw-variable 발견기는 고정 문자열 정렬과 변수 후속 연결을 학습했다. 최근 REC table10은 추상 memory의 parity 전이를 전체 원문 loss로 골랐지만 관측값 슬롯은 아니었고 shared[m,c] Read에 local odds 격차가 남았다. 이번 후보의 차이는 관측값을 담는 슬롯 환경의 불확실성과 그 Write 동작에 미래 관측 책임량을 돌리는 식이다. 전체 원문 NLL 자체는 새 Credit 목적이 아니다.

Cycle35/247/328에도 범용 register 프로그램과 passive Write 발견 문제가 이미 있다. 따라서 새로운 register 원리라고 주장하지 않는다. 기존 봉인과 차이 및 실제 실행 허가는 미확인이다. 자연 역할 발견이나 GLIM 고유성을 이미 입증했다고 하지 않는다.

## 명시적 상태와 갱신

State는 s=(r1,r2), 각 r은 관측한 canonical GLIM 음절 코드워드 또는 EMPTY다. r값을 의미 embedding으로 변환하지 않는다. 상태별 확률 b_t(s)는 불확실성 통계다. 서로 다른 코드값은 동일성/가역 합법 출력에 사용하고 내부 마스크는 아래 controller 입력에서만 역할을 한다. 단순 값 보존 자체의 GLIM 고유성은 없다.

Write 연산은 KEEP, LOAD1(y), LOAD2(y), SWAP의 네 개다. 관측 후 y가 한글이면 LOAD가 해당 슬롯에 y의 canonical code를 쓴다. 비한글 LOAD는 KEEP으로 정의한다. EOS 이후에는 외부 문서 경계 계약으로 EMPTY 환경에 복귀한다. 같은 다음 상태로 가는 서로 다른 연산의 확률은 합하지만 연산 책임량은 따로 보존한다.

Write 확률 π_t(a)는 직전 두 관측과 현재 관측의 packed 필드 마스크 및 boundary/Han flags로 softmax를 계산할 후보다. 이 controller 계수는 전체 관측 loss에서 학습할 대상이지 정답 역할표가 아니다. 후보 controller 문법·마스크 선택·벌점은 아직 동결하지 않았으므로 현재 이 문서는 실행 계약이 아니다. 시간 번호/목표 위치/생성기의 역할 라벨은 입력으로 주지 않는다.

## Read와 합법 출력

예측 전 raw prefix에서 λ0,λ1,λ2를 계산해 합1로 둔다. 이는 부모/slot1/slot2의 세 Read 경로다. R의 한글 질량 m과 조건부 R_H를 사용한다. 비한글 y에는 E_s(y)=R(y). 한글 y에는 E_s(y)=m[λ0 R_H(y)+λ1 D_r1(y)+λ2 D_r2(y)]. D_r는 관측된 합법 음절 r의 점질량, EMPTY는 R_H 복귀다. 양의 부모와 λ0>0이면 전체 지원을 보존한다. 새 자연 API에서는 m 및 R_H가 정확해야 하며 원문 target 점확률로 m을 대체하면 안 된다.

Q_t(y)=sum_s b_t(s)E_s(y). 관측 뒤 e_t(s)=b_t(s)E_s(y_t)/Q_t(y_t), 그 뒤 b_(t+1)(s')=sum_(s,a:T_a(s,y_t)=s') e_t(s)π_t(a). 예측·관측·Write 순서를 지킨다. 구간 Compose는 확률 전이 커널의 순서 있는 합성이고 서로 다른 학습된 controller를 임의 병합하는 합성은 아니다.

## Credit

관측된 전체 시퀀스의 likelihood는 product_t Q_t(y_t)다. 미래 관측의 backward likelihood로 각 앞선 (s,a,s')의 posterior 책임량을 계산한다. Write softmax의 logit gradient는 같은 입력에서 π_t(a)-posterior_expected_action_t(a)다. Read의 경로 책임량도 posterior state×관측 emission의 경로 분해로 계산한다. controller가 같은 특징에서 공유되면 시간별 gradient를 그 계수로 합한다. 학습 전 forward 분포는 미래를 읽지 않으며 backward는 학습 Credit에만 쓴다. 전체 최적화는 일반적으로 비볼록이며 전역 최적을 주장하지 않는다. 슬롯 이름 순열의 비식별성은 허용하고 예측의 전이를 평가한다.

## 초기 대칭과 비용·판별 계약에 남은 것

두 슬롯의 LOAD 확률·Read 가중치·초기 상태를 모두 대칭으로 두면, 슬롯 순열에 불변인 forward 분포에서 SWAP은 관측 예측을 바꾸지 못한다. 이 초기화에서 순수 gradient가 대칭을 자동으로 깬다고 기대하면 안 된다. 역할 teacher를 넣는 대신 작고 결정적인 슬롯 방향 편향과 그 편향을 뒤집은 시작의 예측 동치/안정성을 계약에 명시해야 한다. 현재 편향 크기·최적화기·반복수는 미정이다. 별도 시작 중 가장 좋은 평가 결과를 골라 성공으로 세지 않는다.

서로 다른 관측값 K개에서는 슬롯 환경이 최대(K+1)^2개다. 모든 시각을 저장하는 forward/backward 임시 상태 수는 최악 O(T^3)로 커질 수 있다. 분포를 몰래 beam/prune하지 않는다. 상한 초과는 STOP이며 코드 작성만으로 확장성 우위를 주장하지 않는다.

우선 작은 부품 계약을 구체화할 때는 finite joint parent, 원시 합성 기호 최대8개, 상태 최대128개, 관측 최대8회, CPU10초/128MiB/1회로 고정하고 완전 경로 열거와 forward likelihood·Write posterior·수치 gradient를 비교한다. 미래 suffix 개입은 앞선 online prediction이 동일해야 한다. 이는 실행 제안이며 현재 실행하지 않았다. 합성 생성기·정확 입력·controller·정적 기준·이전 봉인 관계를 동결한 뒤에만 실행 허가를 판단한다.

이후 학습 진단에는 같은 두 슬롯/같은 raw 접근의 고정 Write, 최근값 저장, 단순 COPY, abstract q, NO_WRITE를 강한 대조로 둔다. 반복 입력 없이 값 보존이 필요 없는 음성 과제, 한 사건의 먼 값을 나중에 요구하는 과제, 같은 첫 관측에 다른 긴 후속이 붙는 과제를 포함한다. 미래 정답 역할/주소/문법 표지를 학습기에 제공하지 않는다. 결과가 단순 recency와 같으면 새 Write 성과가 아니다.

정확 부품/합성 학습 양성이 있어도 자연 실행으로 자동 이동하지 않는다. raw 문서 replay, 전체 원문 부모, 관측값 단위/경계, controller 문법, 관계지원, 동결 새 문서·단어군, 총비용 계약을 구현하고 승인 범위를 확인해야 한다. TRUE/SHUFFLE/독립 JAMO 및 정수 실행기를 비교한다. 값 복사만으로 전단사에 불변이면 범용 register 성과이고 GLIM 구조 효과는 아니다.

이번은 우선 후보 설계이며 현재 채택/실행 단계로 확정하지 않는다. ①100%(4/4),②83%(5/6),③통합·④구조 실행 이점·⑤일반 예측 확장·⑥Transformer 초과 각각0%·대기. 새 성능 증거 없음, GOAL 미완료.
