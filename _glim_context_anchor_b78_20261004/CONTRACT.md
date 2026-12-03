# B78: source에 결속된 raw 문맥과 현재 query의 공동 호출

LM 인과 경로: 완료 source word → 이미 관측한 raw 뒤chunk를 source의 anchor로 보존 → 현재 마지막 완료 rawchunk query와 anchor의 공동 증거 → 익명 source들의 wholeword COPY/NONE 선택 → 새 word값/문서의 전체 우도. B9가 이미 표식 결속/무결속을 비교했으므로 결속 자체를 새 원리라 하지 않는다. 이번 차이는 고정4조사·2어근·A/B/OTHER 대신 raw anchor/query와 B77의 전체어절+boundary latent Credit를 연결하는 작은 자연 개발 실험이다. B8 source 자체 공기graph/B47 같은좌표bit계수/봉인 suffix PPM의 재실행은 아니다. 역사 전체 신규성 인증·의미 query 발명·GLIM 고유성으로 주장하지 않는다.

## 고정 입력과 자원

B77와 동일 노출 TRAIN26/EVAL25, 동일 source8개, 동일 BASE와 COPY boundary/component likelihood를 재사용한다. 부모는 기존 B71의 OOF opposite13 TRAIN/같은 두13부모 매문자 EVAL혼합. B77 GLOBAL9확률을 더 강한 prior/기준으로 동결, COUNT_ROUTE도 그대로 비교한다. 변경되지 않은 wholeword mixture/원문파싱/부모/encoder 감사는 hash로 재사용하고 새 anchor/feature/학습/점수를 검산한다. EVAL 문서/records/L은 새 모델 freeze 뒤에만 의미 내용으로 읽는다. 기존개발자료이며 독립최종확인 아님. 보호 corpus/GPU/외부모델/새자료/봉인재실행 없음.

child누적120초·512MiB·thread1: smoke10/main50/audit55/오류수정잔여5. 실패/수정도누적하고 source/LOCK/모든WATCH 보존. 모델/문턱/lexicon/iteration/regularizer/후보는EVAL보고바꾸지않는다.

## 인과적 State와 주소

원문 whitespace chunk는 empty/비한글/문장부호도보존. history는B77와같은완료 pure-Han word8개. 각 source occurrence의 anchor는 그 바로 다음 rawchunk가 **완료된 후**에만 채운다. 이후chunk로덮지않는다. 다음chunk가현재예측target이면anchor는NULL이다. 문서마다리셋. query는현재target전 마지막완료rawchunk(빈chunk도포함), 처음엔NULL. raw문맥변수는역할/술어 정답으로부르지않는다.

TRAIN pure-Han word occurrence의 상위64개를빈도내림차순/문자열동률순으로lexicon에등록한다. OTHER=0,64lexemes=1..64,EMPTY=65,NULL=66; address알파벳67개. canonical58 tuple을원래가역word값주소로만 사용하고 embedding은만들지않는다. 후보source word자체는관계주소의별도필드로넣지않지만 query/anchor가source와동일값인경우가있으므로 완전한변수치환불변이나source이름과독립된의미규칙이라고주장하지않는다. TRAIN밖source값의실제전이로범위를판단한다.

## Read/Write/Compose/Credit/LegalOutput

기존9component likelihood L을유지하고 prior GLOBAL p를고정한다. 각actionlogit z=log p+관측전주소의scalar잔차. θ=softmax(z), Q=Σθ_jL_j. NONE/missing-source BASE복귀,중복출력질량합,wholewordlatent유지,실제whitespace/EOS 모두B77계약. 이곳은fullwordCOPY 선택이고glyph변환/새완성형합성아님.

주소잔차3종: Q(q,action)67×9, A(anchor)67, J(q,anchor)67². scalar파라미터표이며학습wordvector아님. query-only/anchor-only/additive/full은같은주소와후보를공유. J는각갱신후uniform alphabet의행/열평균을제거해row/column sum0으로제약하여marginal Q/A와joint값을구분한다. 이projection은미관측주소에작은값도만들수있으므로빈주소를항상0이라고주장하지않는다. 실제활성주소/lexicon/원문시간/메모리를공개한다. 작다는것과총비용우위를구분한다.

Credit의정확한log Q 미분은posterior responsibility−θ다. 주소별sum으로합치고L2 λ=4(계수별) regularizedTRAIN우도를40회갱신한다. diagonal Fisher를preconditioner로만쓰며Newton최적해라하지않는다. step coordinateclip0.5, line search1,1/2,...,1/128에서최초nondecreasingregularizedobjective를선택;8개모두미달하면그회차유지. 초기β=0,기준prior동결. 합성finite-difference/독립raw주소와fit재생을검산한다. target을sourcehardlabel로주지않는다.

Compose는원문관측후책임/주소증거의합이며document간실제source값을공유결속하지않는다. frozenEVAL에서는Write/fit없음.

## 대조

GLOBAL/COUNT_ROUTE B77고정, QUERY_ONLY(Q), ANCHOR_ONLY(A), ADDITIVE(Q+A), UNBOUND(Q+평균bag A+J), BOUND(Q+A+J), SHUFFLE_BIND(BOUND구조별도학습), BOUND_SWAP(BOUND계수를anchor교환입력으로적용)이다.

UNBOUND는순서없는anchor multiplicity의평균으로모든validCOPYaction에동일A+J값을준다. anchor배열의위치나source순서는UNBOUND학습특징에남기지않는다. QUERY head의거리조건은같은baseline정보로보존된다. SHUFFLE_BIND/BOUND_SWAP은현재validsource에붙은anchor목록을역순결속하며source/query/anchor multiset은유지한다. 미래정답과무관한fixed permutation이다.

별도사전mechanism진단: SELECT_ONLY는ADDITIVE의total validCOPYmass를유지하고BOUND의validCOPY내분배만적용; GATE_ONLY는BOUND의total validCOPYmass를유지하고ADDITIVE의분배만적용. missing/NONE는BASEmass로합친다. 둘다정답전계산하는합법분포다. 비복사음성에서SELECT_ONLY와ADDITIVE는정확히같아야한다. 이진단은새로학습한모델/성과채택후보가아니다.

## 판정

primaryLIMITED_BOUND_GAIN은BOUND의전체원문과priorunseen-pool층손실이GLOBAL/COUNT_ROUTE/QUERY_ONLY/ANCHOR_ONLY/ADDITIVE/UNBOUND/SHUFFLE_BIND/BOUND_SWAP보다낮고, BOUND−ADDITIVE 문서bootstrap2000 seed7801의95%하한>0, SELECT_ONLY−ADDITIVE 전체gain>0, 실제TRAIN밖copiedtarget20종류/8문서표본을모두통과할때다. 후자는기존B77 정의(TRAIN pure-Han wholeword집합)이고형태소/substring격리의미아님.

표본미달INCONCLUSIVE_SAMPLE;승패미달NO_GAIN_IN_RAW_ANCHOR_BINDING_SCOPE. SELECT_ONLY미달이면추가source선택이득미확인으로읽고GATE_ONLY도함께비교한다. SELECT_ONLY단순양수만으로안정적선택개선을입증하지않는다. J제약은파라미터중복을줄이며자연문맥의인과효과분리증명은아니다. 실제교환으로주소가달라진사건수를공개한다. 작은개발양성은②완료/semantic주소/GLIM소유권/총비용/Transformer승리아님. candidate대조의활성주소/파라미터/질의비용차이를숨기지않고물리적compiledcostbenchmark는별도다.

①100%,②83%기존체크리스트·현재,③~⑥0%대기,goal활성·목표0%유지.
