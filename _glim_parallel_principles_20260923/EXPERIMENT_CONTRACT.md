# C 문맥 공유 단위 학습 — 사전 실행 계약

2026-09-23. root가 결과를 보기 전에 고정. 이번 라운드에서 학습하는 후보는 C 하나다. A 마스크 논리 검사는 학습 없는 유한 encoder 반례 확인이다.

## 질문과 고정 사항

직전 두 글자가 한글인 위치에서 `a=2*older.bit10+newer.bit15`라는 고정4원자를 쓴다. 그 뒤 실제 완성 문자/EOS를 공동 categorical 출력으로 배운다. 네 원자의 모든15분할에 각1/15 prior를 주고 FIT 종료의 최대 적분우도(MAP)를 한 번 선택한다. 1e-10 이내 동점은 restricted growth string 사전순이다. FIT에서는 원자 통계만 기록하며 당시 MAP 정책의 예측 성과는 주장하지 않는다. TEST는 원자·분할·prior 전부 동결한다.

각 block의 Dirichlet prior α와 α0는 동일하다. POOL 1개 block과 FULL 4개 block의 총 prior 질량은 다르다. 분할별 균등은 block 수별 균등이 아니다. 원자 카운트를 합쳐 각 분할의 block 카운트와 순서 있는 출력열의 적분우도를 복원한다. 다항계수 없음. 출력별 count0인 항은 gamma 차이가0이므로 생략한다. 독립 audit는 lgamma식을 복사하지 않고 관측 전 순차 확률 log합으로 검산한다.

## 입력

1. 합성 SAME/CROSS/SEPARATE. 출력 '가나다라'4개, 원자당 FIT320/TEST320. 분포(.7,.1,.1,.1)를 SAME에서는 모두0번 회전, CROSS에서는 원자0/3은0번,1/2는1번 회전, SEPARATE에서는 원자번호만큼 회전. 정수 카운트를 정확히 맞춘다. 순서는 SHA256(case/split/atom/index)로 정한다. 각 원자의 문맥은 canonical encoder에서 각 비트 값의 사전순 최소 음절을 골라 만든다. 반복 문맥이며 새로운 문맥 전이 검사가 아니다. α=(.5,.5,.5,.5). 확률의 표본 변동을 줄인 이익은 주장하지 않는다.
2. 자연 개발 자료: `_glim_context_routes_20260919`의 잠긴 MODEL_LOCK warm_documents 26개를 그 순서대로 사용한다. 앞13문서는 prior 전용, 뒤13문서는 분할 FIT 전용. TEST는 같은 폴더의 기존17문서. FIT SHA256 `76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5`, TEST SHA256 `650fc28a566c7a31348402e9eaa053f83be8b040f835eb0b20df23e51f87a571`. 원문/문단순서 보존, 문단마다 문맥리셋, EOS=0x110000. 원문 HTML 흔적도 기존 계약대로 그대로 보존한다.
3. natural prior: 앞13문서의 모든 문자+EOS 빈도 f와 총 n에서 q0(y)=(f(y)+8/1112065)/(n+8). 전체 Unicode scalar+EOS에 양수이며 surrogate 제외. α(y)=32*q0(y), α0=32. prior 문서는 분할 FIT에 다시 넣지 않는다. 문서ID/원문 교집합을 기록한다. 기존에 본 TEST이므로 새 독립 확인이라고 하지 않는다.
4. 자연 FIT/TEST는 HH 입력 문맥만 추린다. 정답은 비한글·공백·숫자·EOS를 제외하지 않는다. 단위는 bits/HH사건이며 전체LM BPC가 아니다. 앞선4.802 BPC와 숫자로 승패 비교하지 않는다.

## 대조와 판정

- POOL=0000, FIRST=0011, SECOND=0101, FULL=0123, SELECTED=FIT MAP. 자연 TEST oracle 선택 없음.
- TRUE는 canonical 정수 shift/AND. TOKEN_INFO는 음절ID별 같은 bit10/15 조회표를 문자열 인덱스로 독립 구성. 분할·카운트·확률 같아야 한다. SHUFFLE는 과거 잠긴 전체 합법 코드 permutation을 그대로 쓰며 자연자료에서만 같은 실험을 한다. 원자 점유율을 공개한다. SHUFFLE의 서로 다른 정보/점유율을 GLIM 소유권 확증으로 오해하지 않는다.
- 합성 원리 PASS: SAME0000/CROSS0110/SEPARATE0123 선택, 모든 분할 evidence와 독립 순차값 차이≤1e-9, shard 카운트 합 정확 일치, 확률합 오차≤1e-12, CROSS SELECTED가 POOL/FIRST/SECOND 각각보다≥.05 bits/event 개선.
- 자연 계산 정확성: evidence 차이≤1e-8, 확률≤1e-12, TOKEN_INFO와 TRUE 모델·예측 동일, TEST 전후 상태hash 동일.
- 자연 공유 신호 문턱: FIT에서4개 미만 block 선택 + TEST FULL 대비≥.01bits/HH사건 절감 +17문서 중≥9문서에서 엄격한 손실 감소. 통과해도 LIMITED_SIGNAL(이미 본 개발 자료)이며 단계②완료가 아니다. FULL을 선택하면 이 고정4원자에서 공유 채택 근거 없음(NO_GAIN_IN_SCOPE). 문턱 미달·실패 후 α/원자/seed/분할/자료량을 바꿔 재시험하지 않는다.
- A 사전 반례: 중성14비트 중 비상수·다른열과 중복되지 않는 최저 비트 삭제가 합법 중성 equality를 바꾸는지21×21 전수 검사. A의 학습·표현 전이 시험이 아니다. 결과를 보고 수정된A 실험을 덧붙이지 않는다.

## 예산·산출물

CPU child 누적240초/각256MiB. run.py 최대60초, audit.py 최대60초, 일반 구현 오류 수정은 남은 총예산 안에서 이력 보존. 실행 시 watch.py로 시간·peak working/private/commit 감시, 모든 시도 append 기록. GPU/외부모델/유료API/타이밍 반복 없음. 문서·코드 작성/읽기 시간과 실험 child 시간은 구분한다.

입력·계약·구현 hash LOCK, 모델별 원자/분할 상태, 전체 평가확률, 문서별 손실, 결과, 독립 검산, 완료 hash 목록을 저장한다. raw/encoded자료, 원자+활성상태, 분할metadata, 코덱/조회표, 최대RSS·commit과 준비/학습/선택/평가시간을 보고한다. 본 원자 모형과 이전64모형은 다르므로 쓰기 감소를 동일 예측 가속이라 하지 않는다. 완료 후 자동 추가 실행하지 않는다.
