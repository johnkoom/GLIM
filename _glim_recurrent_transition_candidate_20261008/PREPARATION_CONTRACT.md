# 관계 전이 프로그램 학습기: 구현 준비 범위

상태는 IMPLEMENTED_CORE_UNEXECUTED_NOT_READY_FOR_NATURAL_RUN이다. 직전 GOAL turn은 저장 graph의 self-loop와 absorbing fallback을 확인한 progress다. 이번에는 그 결과를 바탕으로 learner.py/features.py를 구현한다. 새 자연 입력 읽기·학습·채점·학습기 fixture·GPU는0이다. 이 파일은 자연어 실행 승인이 아니다.

준비 작업은 source 읽기·쓰기·AST/compile 검사와 수학적 계약 검토다. build 검사1회·CPU10초·산출물1MiB다. 코드를 import하거나 fit/rollout/frozen_loss를 실행하지 않는다. 오래된 LOCK/RESULT와 GLIM_DEFAULT_GOAL을 수정하지 않는다. 중요한 메모는 사용자의 자동 저장 지시에 따라 별도 ad_hoc note로 남긴다.

## 목표와 변경한 실패 메커니즘

LM에서 원하는 장점은 여러 입력 조합에 공유 관계를 재사용하고, 처음 보는 정확 glyph/어절 주소 때문에 모든 과거 관계를 공통 fallback으로 지우지 않는 것이다. 현재 한 판의 그래프는 다 반복에는 관계를 유지했으나 미관측 '더' 경로에서두 역할이 공통 fallback으로 합쳐졌다.

새 코드의 전이 δ는 관측 input의 부분 bit 조건으로 정의한 total function이다. 정확 glyph/prefix가 학습에 없어도 condition tree는 한 successor를 선택한다. 이것은 unknown 의미 정답을 맞힌다는 보장이 아니다. 새 입력에서 어떤 successor가 옳은지는 자연어 이전 검증이 필요하다.

`q_t → 정답 관측 전 다음 출력 → 실제 glyph y_t 관측 → partial-bit condition → q_(t+1)`

학습은 q0 하나와 모든 입력을q0로 보내는 전이로 시작한다. 기존 qtree leaf의 bit 조건을 나눠 새 상태를 만들거나 기존 상태로 reconnect한다. 새 상태의 outgoing tree는 기존 destination에서 clone한다. LOCAL clone과 원래 destination을 새 상태로 다시 잇는 RECURRENT clone 모두 후보다. 어느 쪽도 무조건 채택하지 않는다. 후보마다 전체 PROP 원문을 새 전이로 읽고 state count와 실제 손실을 다시 계산한다.

q가 역할 정답이라고 외부에서 제공되지 않는다. canonical/packed bits와 문장 구조 detector는 주어진 표현이다. 다음 관측 C는 출력의 학습 정답이며 입력 state의 교사 label이 아니다. 유한 상태 search, tree와 count 평활화는 범용 원리다. 자연어 법칙이나 세계 최초 발명을 주장하지 않는다.

## 실제 부품 정의

|부품|현재 구현|
|---|---|
|State|정수q≤4와 transition trees; hidden float vector 없음. 문서 시작q0|
|Write|q_t에서 실제 eligible word-start C19의 integer count 증가. parent raw 출력은 별도 동결 자산|
|Credit|전이 변경 후 전체 PROP 재생, 문서 제외 count의 전체 원문 손실+명시적 description/search penalty. 선택 graph 자체는 같은 PROP를 사용하므로 독립 OOF가 아님|
|Read|정답 관측 전q_t의19Ccount로 합법 조건부C분포를 계산. 다른 출력 단계·비한글·경계·EOS는 기존 부모와 통합해야 함|
|Compose|고정 transition function의 연속 적용. bit guard tree의 함수 합성만이며 학습 graph의 합성은 아님|
|LegalOutput|caller가 공급하는 합법 부모/조건부V,T를 상속한C분포. 전체Unicode adapter와독립검산은 아직 미구현|

19개의 count는 emission 통계다. 입력 embedding이나 dense hidden state가 아니다. lexical 부모는 기존 state/word address를 사용할 수 있다. 새 q 자체가 raw prefix/완성 어절을 다시 조회하지 않는다는 주장과 전체 부모의 주소가 없다는 주장을 구분한다.

## 정확한 핵심 식과 필요한 row 계약

eligible Han output의c에 대해 pC=(n[q,c]+64 p0C)/(N[q]+64), Q=(R_y+R_H pC pV|C pT|CV)/2다. p0C는 해당 prediction-time 부모의R_C/R_H여야 한다. ROOT의 empiricalCprior를 또 넣어 같은 count를 두 번 평활하지 않는다. qcount0이면 caller의 fixed_probability로 돌아간다. eligible되지 않은 모든 원문 출력도 fixed_probability다.

row에는 observed_code, fixed_probability와 optional c/lexical_probability/han_mass/prior_c/tail가 있다. c는 실제 다음 출력의 초성이고 tail=pV|C·pT|CV다. observed_code는 현재y_t이므로 Read에서사용하지 않는다. frozen_loss는 probability부터 계산하고 이후 route를 호출한다. corpus/parent adapter는 이 row를 정답 관측 전 history와 실제 output candidate에서 구성해야 한다.

row 계약의 의미·유효범위·전체 parent 보존은 이번 source 구조 검사로 검증되지 않는다. native codec도 부모처럼기존 검증 자산을 받도록 구현했으며 full roundtrip을 새로 실행하지 않았다.

## 고정 코드 상한

states4, guards 총6, accepted edit 최대6, source-leaf/bit shortlist8, input branch support64, proposals384/한 representation이다. 조건 분할은 visited input으로만 균형 지원순 선정한다. 같은 leaf의 PROP input partition 또는 보수 partition이 같은 bit는 중복 제거한다. 미래 입력에서의 predicate 동치는 아니다.

description surrogate는 각 guard의bit index+branch 비용과 leaf successor index 비용이다. serialized program의 실제 byte수나 MDL 최적성 증명이 아니다. proposal의 손실 이득은 description 증가와log2(batch_size+1)보다 커야 한다. 전역 search 최적성·familywise 통계유의수준은 없다.

입력은 TRUE/SHUFFLE의58bit+Han/space flag, JAMO의15bit+같은flag, TOKEN14bit+같은flag다. runtime predicate는 실제 integer shift/AND로 읽는다. fullglyph가 관측된 뒤 guard를 선택하는 boundary transducer이며 매bit마다q가바뀌는parser라고 부르지 않는다. 비한글identity는 이qdriver에서 한 범주로 합쳐진다. 부모 출력의Unicode 지원과q가모든Unicode관계를학습한다는주장은 다르다.

ONE_STEP 대조는 관측 후 nextstate를 δ(0,observed_code)로 정해 이전 q를 transition 입력에서 제거한다. 다음 출력은그 상태로예측한다. source leaf를0에서읽어야 하므로 sites의origin도0으로 고정했다. emission q_t를0으로만강제하는 RESET과다르다. ONE_STEP도 별도로count를fit해야 하고효과가아직검증되지않았다.

## 가장 가까운 과거

- ALERGIA/PQBA: 저장 trie의 통계적 상태병합이나 정확 prefix state lookup이 아니다. partial predicate로 total successor를 만드는 discrete program edits다. 이 차이가 자연품질 우위를 보장하지는 않는다.
- Cycle15 PROGRAM_SEARCH_REDUCTION: fixed registers의 predictor search는 finite automaton이라는 선행 검토를 인정한다. 당시 CODE/TRAINING NOT_RUN이고 자연spec·canonical shortness가 없었다. 이번에는 좁은 next-C stochastic emission과 raw loss, transition edits를 실제 core로 구체화했다. 기존 BLOCKED_REPEAT 판정을 수정하거나 이번 준비로 실행 봉인을 해제하지 않는다.
- B134/B135/B139/B140: 역할 조건에서 Read/출력field/count를 고르는 선행이다. 새 core는 전이δ를편집할 때 이후 원문의q배정도바뀐다. 기존class·Read계수의작은수리가 아니다.
- B87: source/context 위치 역할은제공됐고bit조건이Read odds를고른선행이다. 새q는전체observed stream의전이로얻는다. word-start eligibility는여전히제공된구조조건이다.
- DHBA: persistence/wildcard loop는이미선행이다. recurrent clone 자체를새발명이라고하지않는다.

## 다음 자연어 연결의 검증 설계 초안

후속 입력 후보는 기존 반복노출A13의PROP6/CONF7과B13개발이며새독립문서가아니다. corpus/parent row adapter, role-independent CONST/ROOT identity, full raw inherited references, six fit paths(native/JAMO/SHUFFLE recurrent+ONE_STEP), freeze후CONF·B접근과audit/watchdriver를구현해야한다. 현재구현안은그 runner가 없으므로 READY가아니다.

품질과구조gate는별개다. recurrent native의고정후손실이ROOT/FIXED/ONE_STEP 등강한단순대조보다좋아야관계전이학습의개발양성이다. native가정보같은JAMO/SHUFFLE를별도로이겨야native구조기여를검토할수있다. 실제 shortlist·도달state·count·지원·평가proposal 수를같은최대값과구분해기록한다. 독립새입력재현이단계②의마지막관문이며개발양성으로대체하지않는다.

해당자료의예측기회·전체분모와실용최소이득을고려해각문턱을사전동결해야한다. 이전toy의0.02실패판정은바꾸지않는다. 익숙한비트수·state수·seed·tau를점수후바꾸지않는다. 실행시간/메모리/탐색cap도runner와함께고정해야한다. 현재cap미정이므로실행허가는요청하지않는다.

현재 단계①100%(4/4),②83%(5/6),③~⑥0%대기이며GOAL active다. 이번원천core구현은실제성능이나단계달성이아니다.
