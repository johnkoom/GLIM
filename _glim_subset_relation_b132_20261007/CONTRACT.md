# B132: 비트 조건으로 입력집합과 출력부분집합을 함께 선택

2026-10-07. 활성 GLIM GOAL의 작은 CPU 진단이다. 직전 B131은 학습·확인·독립 감사로 새 실패 범위를 확인한 progress다. LOCK/CLOSURE와 기본 GOAL의 해시를 확인했다. 원본과 기존 실행 금지는 유지한다.

## LM 역할과 바뀌는 가설

글림 종성 low23 입력주소와 초성 high21 출력주소에서 짧은 조건을 선택한다. 관계의 일부 상대 비율을 공동으로 추정하면서 source별 출력부분 질량을 유지할 수 있는지가 질문이다. 구조 주소 → 공유 규칙 학습 → 조회·합법 출력 → 통합·총비용 → Transformer 비교의 단계②다.

B131은 C19 전체 평균/N 공유를 선택했다. B132는 입력 G와 출력 S의 직사각형을 학습 단위로 선택한다. 고정 전문가의 신뢰 조정과 구분한다. 조건 언어는 사전 고정하며 언어 자체를 발명·학습했다고 부르지 않는다. 조건부 확률·부분 pooling은 일반 수학이다.

CFOR/B114의 count/조건부 출력,R prior를 계승한다. QOR632/634는 고정 출력군의 신경 잔차와 공동 softmax를 사용했다. 이번은 count에서 G,S를 선택하고 S질량을 source별 보존한다. B109~B111의 입력조건/공동출력 지원,B75의 exact 숫자 공유와도 구분한다. 원시 코드의 모든 과거 의미 중복 검토나 새 발명 독창성 증명은 아니다. source count 보존만을 새로운 변경으로 부르지 않는다.

## 고정 bank와 자원 범위

자연 count를 보기 전에 모든 합법 글자에서 field bank를 만들었다. G는 종성23비트 중 literal 하나 또는 ALL이며 적어도2종성을 포함한다. S는 초성21비트 중 literal 하나이며2..18초성을 포함한다. 동치 mask는 최단·사전순 descriptor로 축약한다. G39/S28,PART1092후보,WHOLE39후보다. PART_TRUE/WHOLE_TRUE/PART_SHUFFLE/PART_JAMO의 총3315후보를 전부 평가한다.

두 literal까지 양쪽을 허용하는 정적 검토는 G282/S163,4경로138180후보였다. 먼저 가정한8748범위 검사에서 AssertionError가 났다. 자연 학습은 없었다. 정적 기하를 보고 한 literal 언어로 축소했고,이 결정은 자연 이득을 보고 한 선택이 아니다. 두 literal conjunction과 임의 membership은 이번 후보 언어 밖이다. 해당 전처리/설계 벽시계는 child 시간과 별개다.

CPU1thread,main30초/audit30초/실패 포함 child 합60초,256MiB,산출물64MiB. 각 child1회이며 cap 뒤 자동 재실행·예산 확대는 없다. 일반 구현 오류는 원본과 비용을 보존하고 남은 예산에서만 수리할 수 있다. GPU·유료·새 corpus·teacher·외부 가중치·봉인 재실행0.

## State/Write/Compose/Read

State는 문서별 source28×출력C19 정수count,기존 glyph count/R,최대4규칙의 G,S와 literal 프로그램이다. Write는 목표 이전 두 한글 중 마지막 글자 종성 주소로 다음 C count를 기록한다. 공백에서도 두 한글 이력은 유지하고 문서에서 reset한다. 순차 온라인 의미 학습기로 부르지 않는다.

Compose는 문서별 정수 count 덧셈이다. 같은 source에 적용되는 출력 S는 서로 겹치지 않아야 한다. G와 S가 모두 겹치는 두 규칙은 충돌이다. disjoint rectangle은 원래 SEP를 기준으로 독립 적용하며,앞 규칙의 변경 확률로 다음 질량을 다시 계산하지 않는다. 임의 겹침 합성을 가정하지 않는다.

b_s(c|x)는 source별 SEP C확률이다. m_s(S|x)는 그 S합이다. g_G(c|S,x)는 `(n_Gc+64*r_C(c|x))/(N_GS+64*r_C(S|x))`다. source s∈G의c∈S에서p'=m_s*g_G,나머지는b_s를 유지한다. 유효 부분 평활량은64*r_C(S)이며 모든S에서64라고 쓰지 않는다.

N_s 전체0는 source의 모든 규칙을 건너뛴다. N_GS0는 해당 규칙만 건너뛴다. 공통 원래 SEP/pooled 복귀를 유지하며 다른 disjoint 규칙은 적용한다. 규칙 순서와 무관하게 source별S질량/밖확률/전체질량1을 보존한다. S내개별확률과부모비중은바뀐다.

V|C와T|CV,tau64,`Q=.5R+.5Hanmass*p'_C*p_V*p_T`를 고정한다. 비한글·EOS·과거두한글부족은R다. 출력좌표의Smembership은확률함수의출력정의이며,미래정답으로입력조건이나selector를고르지않는다. 기존R양수지원과조건부정규화로미등록합법글자도지원한다. 새어절품질을입증하는것은아니다.

## Credit/확인/배포

PROP6[0,9,13,24,28,32],CONF7[38,49,53,69,80,84,88],A13/20694기호,B13[2,11,22,26,30,34,47,51,55,78,82,86,90]/24040기호를 유지한다. B116노출 새자료는 사용하지 않는다. B128의6문서제외부모와PROP전체부모를고정한다. 신규부모fit0이며19C주변확률을새로투영·검산한다. PROP bank는합법코드에서고정했지만OOF점수를후보선택에쓰므로독립OOF성과나독립최종평가로부르지않는다.

PROP의모든후보를다른문서count와제외부모로평가한다. 전체Q raw로그우도이득이7자리반올림후양수인후보를gain내림차순,Gmask/Smask사전순으로선택한다. 기존선택과충돌하지않는최대4규칙의누적경로를저장한다. disjoint출력좌표의gain은SEP대비가산적이며최적set packing보장은없다. PROP에기술길이절약으로음수이득을허용하지않는다.

CONF에서는그PROP누적경로의규칙만평가한다. 지원은입력G와출력S에속하는관측사건수이며PROP/CONF각16이상,7문서중4양수,rawgain>실제body비트+log2(해당경로전체고정후보bank+1)을요구한다. source전체지원과부분출력지원은다른지표다. body는lenG2+6*LG+lenS2+6*LS이며ALL도길이2bit를저장한다.

각PROP누적경로에서거절규칙만제거한다. 승인규칙을임의재조합하지않는다. 최대5path,최종활성description=5header+body합,벌점description+log2(path수+1),문서4양수와rawgain초과를요구한다. NONE의학습description0,실제binaryheader1byte는저장회계에포함한다. selectorheader는version2/K3,각length2/literalposition5/value1이며padding과literaltruthmask를검산한다.

A count·model·selector를저장/reload·동결한뒤에만B행을구성한다. TRUE/JAMO는독립집계/후보선택후동치를확인한다. JAMO는TRUE의동일truthbank를범주membership으로실행하는대조이며별도조건언어발견은아니다. SHUFFLE은B119glyphperm으로입력source만바꾸고출력bank는동일하다. 입력지원분포는같지않다. WHOLE은같은Gbank에서S전체19를쓴다. PART/WHOLE의검색량·벌점차이로단독메커니즘인과를주장하지않는다.

기존49예측을보존하고PART_TRUE49/WHOLE_TRUE50/PART_SHUFFLE51/PART_JAMO52를추가한다. 주모델49,53열에서15/47/48/49/52를제외한48대조,전체개발.002BPC이상개선,문서bootstrap2000/seed13201최강대조하한>0을등록한다. qualitygate통과도노출개발범위의LIMITED_SIGNAL이며native전용/독립일반화/단계②완료/Transformer초과가아니다.

## 검산과종료 범위

audit은새core/run을import하지않는다. Unicode/Counter의raw문서부모count·19C질량·직접다른문서합으로모든후보gain/greedy충돌/CONF/path를검산한다. model/selector/sourcecount/shard합/전체B신규확률·원래49열·targetblind·TRUE/JAMO를확인한다. 첫두활성B문맥×11172합법한글×4모델=89376dense확률을검산하며모든문맥dense전수라고부르지않는다.

합성에서는서로다른S질량과동일상대비율의보존,WHOLE의질량변화,source전체0/groupS0복귀,같은source의disjoint S순서독립,모든C질량/양수지원을생산과독립식으로각각검산한다. 준비/보고/레드팀벽시계·전력·단일배포전체LM비용은미측정이다. sourcecount와추가groupcache·selector·색인·부모를보존하므로저장절감은가정하지않는다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%,GOAL active를유지한다. 학습작동·확인채택·품질·독립검증·전체목표를구분한다.
