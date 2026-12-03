# B139 상대 변화로 배우는 역할: 고정 부모 합성 검사

## 질문과 GLIM의 역할

단계②의 빠진 조건은 자연 관계 발견·선택이 새 단어군·문서의 예측 이득으로 이어지는 것이다. 이번은 그 전 단계에서 공유 단위를 바꾸는 가설을 판별한다. 새 자연 학습·자연 점수·단계 완료가 아니다.

고정 source 부모 위에서 같은 문맥 변화만 공유하면 서로 다른 source 기본법칙을 지우지 않을 수 있다. 역할 membership을 절대 출력표가 아닌 실제 상대 보정 우도로 선택하는 차이를 검사한다. GLIM canonical 주소는 순서 있는 source/context 정체성, 역할 조회, 합법 출력 식별에 쓴다. 내부 구조 조건을 학습에 쓰지 않아 GLIM 고유 품질 이득은 주장하지 않는다. 공유 Read는 이 후보의 미래 연결 부품이며 이번 작은 scalar 실행에는 가져오지 않는다.

## 식과 상태

합성 출력은 합법 한글 2개뿐이다. 고정 부모 b_s와 a_s=logit(b_s)를 제공한다.

q(출력0|source s,context c)=sigmoid(a_s+theta[z_s,u_c]).

z_s,u_c는 입력 GLIM 주소에 붙는 이산 역할이며 학습으로 선택한다. 여기서 역할은 제공한 source/context 위치의 반응 집단이다. 원문에서 주어·목적어의 위치를 발견한 의미 역할이 아니다. theta=0이면 부모로 돌아간다. 부모 표를 고정해 보유하는 것이며 문맥 평균 주변분포가 불변이라는 주장은 아니다. 출력 두 개의 합은1이고 확률은 양수다. 전 Unicode·경계·EOS·미등록 출력에 대한 LM은 아니다.

State: 입력 주소별 고정 부모, source/context 역할 map, 역할쌍 theta.
Write: 정답 관측 뒤 source/context/출력 count를 기록한다.
Compose: 목표 이전 두 완료 단어의 역할쌍을 읽는다. 정답은 입력이 아니다.
Read: 역할쌍 보정을 고정 부모에 적용한다. 미등록 입력은 알려진 source 부모 또는 .5로 돌아간다.
Credit: 실제 Bernoulli 우도와 ridge1로 theta와 역할 membership을 선택한다. 고정 부모 손실의 상수 제거는 수치 표현일 뿐이며 이것만으로 후보 순위가 바뀌지 않는다.
LegalOutput: 제공한 두 합법 출력만 생성하는 유한 진단이다. 자연 LM 합법 출력 관문으로 세지 않는다.

## 가까운 계보와 바뀌는 실패 메커니즘

- B85는 절대 후속 공동표의 우도로 source/context class를 배웠다. B86R는 그 class를 고정하고 source 부모 위에 odds 보정을 배웠다.
- B139는 상대 모델의 우도로 membership 자체를 고른다. 같은 class K/seed/ridge나 solver 수리가 아니다. B86R의 기존 centered 목적식과 log-linear 보정 원리는 계승한다.
- B87도 posterior-prior 증거로 조건을 선택했다. 이번은 고정 비트 shortlist/Fisher 대용점수 대신 제공된 작은 전체 membership 공간과 실제 우도를 쓴다. 상대 증거 학습 자체를 첫 발명으로 부르지 않는다.
- B125~B132는 경험 분포·N·부분집합 비율을 공유했다. 이번은 부모 표를 대체하는 평균 공유 대신 부모 위의 변화 프로그램을 공유한다. 조건부 공유·부분 질량·odds의 일반 원리는 새 수학이 아니다.
- GLIM3-254의 상대 연관량/대비 코드 학습과 GLIM4 bit analogical transport의 prior 대비 log-odds 계보를 포함한다. GLIM52A의 제공 역할 대비 신경 벡터와도 구분한다. 전 역사 비중복·신규성 주장은 없다.
- GLIM4 RPC sparse log-linear Read 계보처럼 정규화된 odds 보정은 기존 통계 부품이다.

## 입력과 숨긴 조합

자연 자료를 읽지 않는다. source4/context4/출력2의 결정론적 fixture다. 부모 [.25,.25,.75,.75]는 제공하며 자연 학습의 결과가 아니다. 생성 역할은 source/context 각각 [0,1,0,1], 보정은 [[ln3,-ln3],[-ln3,ln3]]로 정의한다. 이 진짜 역할을 학습 함수에 전달하지 않는다. 각 입력 셀은100사건, 출력0 count는10/50/90 중 하나다.

대각 4셀은 숨기고 나머지12셀/1200사건만 적합한다. 숨긴400사건 정답은 MODEL freeze 뒤에 읽는다. 모든 source/context는 FIT에 있다. 이것은 처음 보는 입력 조합 검사이며 처음 보는 단어·새 문서·자연 성능 검사가 아니다. 입력 단어명은 역할을 표시하지 않고 주소로만 사용한다.

## 대조·선택·성공 문턱

주 후보 RELATIVE_ROLE_JOINT. 대조는 BASE, GLOBAL_OFFSET, SOURCE_OFFSET, CONTEXT_OFFSET, ADDITIVE_OFFSET, ABSOLUTE_ROLE_JOINT, FROZEN_ABS_ROLE_OFFSET이다.

source/context 각각 최대2역할, 첫 입력 역할0으로 label gauge를 고정한다. 각8분할, 공동64분할이다. 실제 정규화 우도-ridge1/2*sum(theta^2)를 최대화한다. ABS는 source 부모를 그룹의 절대 logit로 대체하는 B85형 유한 대조이며 B85 실제 모델 전체의 재실행은 아니다. FROZEN_ABS는 ABS가 선택한 역할에만 상대 보정을 적합하는 B86형 대조다. ADDITIVE는 같은4 배포 theta에 theta00-theta01-theta10+theta11=0 제약을 둔다. SOURCE/CONTEXT 각8, GLOBAL1, ABS64/REL64/ADDITIVE64/FROZEN1: 총210개의 최대4계수 적합, 각 Newton 최대40회·선탐색20회, 한 ridge1, seed 탐색0이다.

고정 역할에서 ridge를 포함한 우도는 엄밀 오목하고, 최대 gradient1e-6를 요구한다. 점수는10자리 반올림 후 사전순으로 tie를 해소한다. 이 허용차 안의 고정 역할 최적성과 작은64분할 전수를 대규모 자연 전역 최적성으로 옮기지 않는다. 부모4개를 주 후보 비용에서 빼거나 ABS와 전체 용량·정보 사용이 완전히 같다고 부르지 않는다. GLOBAL/SOURCE/CONTEXT는1/2/2개 theta, JOINT/ADDITIVE는4개 theta에 벌점을 적용하므로 ridge 값이 같아도 모든 팔의 정규화 강도가 같은 것은 아니다.

숨긴400사건에서 주 후보가 모든 대조보다 .002bit/진단출력 이상 낮은 손실을 내면 PASS_RELATIVE_ROLE_LEARNING_IN_FIXED_PARENT_SYNTHETIC_SCOPE다. 실패는 NO_GAIN_IN_REGISTERED_SYNTHETIC_SCOPE다. 평가 뒤 주 후보·ridge·숨긴셀·문턱·분할공간을 바꾸지 않는다. 정확성 실패와 품질 실패는 분리한다.

## 예산과 다음 판단

CPU threads1, main15초/audit15초/합30초, 최대메모리256MiB, 폴더64MiB. 한 본 실행·한 감사, 시간중단 재시도0. fixture 준비 시간은 따로 측정한다. 준비·보고·레드팀 비용 중 미측정은0으로 세지 않는다. GPU/teacher/유료/새corpus/보호자료/B116/과거 봉인 재실행0이다. 현재 사용자 실행 GOAL의 작은 CPU 연구 범위로 진행하며 GOAL 문서 개정만을 승인으로 쓰지 않는다.

통과하면 상대 역할 기록의 후보를 유지하되, 미등록 source/context 역할 Read와 실제 관측 부모·정답 전 구조 router를 설계해야 자연 묶음으로 갈 수 있다. 이번 θ/map을 자연 LM에 주입하지 않는다. 실패하면 이 고정 부모·공간·문턱의 후보를 닫고 K/seed/ridge 수리로 양성을 찾지 않는다. 원시 자료·코드·실패·검산을 보존하고 기존 읽기 전용 레드팀을 재사용한다.
