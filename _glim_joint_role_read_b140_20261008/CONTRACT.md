# B140 새 입력의 결합 역할 조회와 합법 원문 확률

단계②의 남은 자연 관계·새 단어군·문서 관문은 유지한다. 이번은 B139의 새 입력 Read 결손을 연결하는 작은 합성 원문 LM 부품 검사다. 실제 자연 자료·Transformer 비교·단계 완료가 아니다.

## 변경과 LM 장점

단어별 기본 성향과 반응 역할을 먼저 따로 확정하지 않는다. 각 새 source의 관측 전 결합 증거를 유지해 공유된 반응 프로그램을 읽는다. 처음 보는 단어 주소에도 같은 초기 prior를 주고 정답을 예측·채점한 뒤 count를 갱신한다. 전역 반응 theta와 알려진 context 역할은 B139에서 동결한 값을 그대로 쓴다. 전역 source/역할 재학습과 θ수리0이다.

부모 후보 b=.05,.10,...,.95와 NONE/ROLE0/ROLE1의57프로그램을 둔다. source별 진짜 부모·역할은 주지 않는다. 가족 prior 합계.5,각프로그램1/114이며 나머지.5는 해당 source의 인과 KT 기본 예측기다. 부모 추론은 이 유한 후보군에서만 이루어진다. 임의 자연 부모나 의미 역할을 배웠다는 주장은 아니다.

각 source의 State는 context class0/1/UNKNOWN×literal 출력0/1의6개 정수 count다. 가족 프로그램의 로그증거는 Σ n(c,y)log p_h(y|c),KT 증거는 logBeta(N0+.5,N1+.5)-logBeta(.5,.5)다. 배경·경계 확률은 모든 전문가에서 같아 후험 계산에서 소거한다. 관측 전에 prior×증거를 정규화해 결합 후험을 읽는다. float 의미 embedding은 없고 source주소에 통계 count를 둔다. 장부는 source수에 따라 커지며 고정크기 상태라고 부르지 않는다.

canonical GLIM은 source/context/문자빈도/literal의 가역 주소이며 내부 구조 조건은 쓰지 않는다. 비한글은 escape 주소를 쓴다. 주소 사용 사실을 구조 고유 품질·속도 이점으로 세지 않는다.

## 합법 출력과 실제 원문

공통 G(w)는 B139 FIT 관측의 문자 count로 학습한 geometric word 분포다. 모든 비공백 Unicode scalar·빈 어절·모든 whitespace 경계와 EOS를 지원한다. surrogate는 제외한다. literal S={B139 출력0,출력1},η=.25로 고정한다. R_b(w)=ηG(w)+(1-η)[b I0+(1-b) I1]. K=R_b(S)는 b와 무관하다. p_b=R_b(literal0)/K다.

q_h(literal0)=K sigmoid(logit(p_b)+theta(role,context)),q_h(literal1)=K-q_h(literal0). S밖은 ηG 그대로다. NONE/UNKNOWN context의theta는0이다. KT 기본은 S내 p=(N0+.5)/(N+1)를 쓴다. 모든 모델은 같은 K·G·경계 B를 쓴다. 문맥별 odds 변화·부분질량 보존은 기존 원리다.

q(prefix u)=η[G(prefix u)-Σ_{w∈S,w starts u}G(w)]+KΣ_{w∈S,w starts u}p(w|S).

다음 비경계 문자는 q(uc)/q(u),경계d는 q(w=u)B(d)/q(u)다. 어절 시작에서 혼합을 고정하고 실제 출력prefix로 합법 다음글자 확률을 읽는다. 끝에서만 역할 증거를 갱신한다. State/Write/Read/Credit를 실제 연결하며 책무는 위 식과6count다. 같은 고정 G/반응library를 쓰는 count장부의 합성은 정수 덧셈이다.

예측기는 실제 'context source target' 합성문서의 모든 어절·공백·비한글·빈어절·EOS를 채점한다. context/source 위치도 손실에 포함한다. 이전 두 완료 어절만 Read입력이며 제공된 문서 안에서 대상 위치를 알려주지 않는다. 입력 words를 보고 source 기본표를 업데이트할 때도 정답 후 한 번만 갱신한다. 이는 합성 원문 prequential 성능이고 자연 독립 평가·적응 없는 정답보류 일반화는 아니다.

## 가까운 계보

B139의 실제 상대 우도와 동결library를 계승한다. B85/B86의 이미 아는 주소 역할 map과 달리 처음 보는 source의 후험을 읽는다. B117/GACTM/B19의 Bayesian 책임·신뢰 혼합은 선행이다. 새 수학이나 최초 잠재 역할 발견이 아니다. B132 부분 출력질량 보존,RPC 합법 sparse 출력 계보를 따른다. RPPER의 현재 확률 같음≠후속 상태 같음 반례도 계승한다. GLIM4 불확실성 운반의 Kalman/Kronecker 상태나 봉인된 CTW learner를 재실행하지 않는다.

반례: 부모.25/역할+와 부모.75/역할-는 한 문맥에서 p=.5로 같지만 다른 문맥은.1/.9다. 결합 후험이 두 가설에.5씩 있을 때 첫 예측은 독립 곱과 같아도 다른 문맥 출력0 관측 뒤 다음 예측은.82 대.66일 수 있다. 이것은 유한 Bayes식이며 자연 결과가 아니다.

## 대조·자료·문턱

JOINT 주 후보,FACTOR_UPDATE(관측후 가족후험을 부모×역할 주변곱으로 투영),MAP_READ(같은결합후험의 최대가설),PRIOR_READ(초기 가족prior와 같은 인과 KT),SOURCE_KT,SOURCE_CONTEXT_KT,GLOBAL_KT. 모든 대조는 같은 입력·G·K·boundary·KT갱신을 쓴다. FACTOR는 같은 부모/역할 주변질량을 보존하되 상관을 버린다. MAP는 Read에서만 확정하며 결합증거를 유지한다.

새12source×192문서,총2304문서다.9source는 부모 .2/.5/.8×3역할,3source는 범위 밖 부모.37/.63 NONE 또는.5에서16문서마다역할교환이다. seed2026100801 하나다. 각source는64문서context0→64context1→64교대이며 일부 UNKNOWN context도 포함한다. source truth는 generator/audit용으로만 둔다. main은 원문만 읽고 전체 예측 저장 뒤에만 이 subgroup정보를 읽는다. θ·prior·grid·η·seed·길이·문턱 탐색0이다.

주 품질 문턱:9개 가족내 source의 전체 합성 원문 기호에서 모든6대조보다 .002BPC 이상 이득. 외부3개 source도 전체 손실을 보고하며 비교회피로 빼지 않는다. 결과는 단일 결정론적 seed의 합성범위다. 검산/법칙 통과와 품질 관문을 분리한다. 관문실패 뒤 shape/seed/role/η/ridge를 조정하지 않는다.

안전식: JOINT는source별 prior.5인 KT프로그램을 포함하므로 모든 prefix에서 L_JOINT-L_SOURCE_KT≤1bit/source다. 입력/출력/경계를 포함한 같은 확률모형·인과갱신에서만 성립한다. 보호 안전성이나 Transformer 우위 주장은 아니다. count 합성·zeroθ 부모복귀·합법확률합·반례·실제58프로그램후험·정답전 ticket을 독립 검산한다.

## 예산·다음 행동

CPU1thread,main15초/audit15초/합30초,256MiB,폴더64MiB,본·감사 각각1회,cap재시도0. prepare는 별도 측정하며 준비/보고/레드팀 전체 비용 미측정을0으로 세지 않는다. GPU/teacher/유료/새corpus/자연 fit·점수/보호자료/B1160. 현재 명시적 실행GOAL의 작은 CPU연구 범위다.

통과해도 자연채택·②완료가 아니다. 결과는 관측 후 적응하며 원문전체를 생성하는 후보부품에 한정한다. 신규 context의 역할 발견은 구현하지 않고 UNKNOWN 기본경로로 간다. 품질이 실패하면 결합상태의 정확성·손해상한과 품질실패를 함께 기록하고 이 고정library의 자연실행으로 자동 확대하지 않는다. 살아남은 후보에만 자연 원문에서 학습한 반응library와 새단어/문서 정답보류 계약을 설계한다.

## 실행 전 감사 보강

실제 생산 prefix 값과 다음기호 확률을 원문 각 위치에 저장해 독립 함수와 대조한다. telescope 일치만으로 중간 prefix의 정확성을 판정하지 않는다. literal/context 역할은 B139 원본과 직접 대조하며 문서의 문맥 순서와 UNKNOWN 위치도 검사한다. θ=0은 생산 Predictor의 별도 고정 대수 fixture이며 품질 재실행·fit·θ수리가 아니다. count 덧셈 합성은 JOINT 증거에 한정한다. FACTOR_UPDATE는 순서 의존적이다. SOURCE_KT 대비1bit 상한은 source주소별이며 전체 문서의 주소 수와 무관한1bit 상한이 아니다.
