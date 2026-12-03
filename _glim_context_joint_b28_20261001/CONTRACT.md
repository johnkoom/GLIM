# B28 기본문맥을 유지한 자연 공동조건 학습

2026-10-01 실행 전 계약. LM 이점 연결은 `관측한 과거 A/B 비트 → 최근 문자/현재접두부 K로도 남는 조건부 후속정보 → 공동조건으로 관측 공유 → 미노출 단어/작성자의 전체 원문 손실 감소`다. B27의 합성 선택기를 자연 원문에서 검사한다.

## 입력·분할·경계

B25 FIT 문자열원문 SHA256 d170a7e4fe14e809ac404f247f4db6f40321e2284efa942fd34b2dc3bc3bf299를 그대로 사용한다. B26의 65문서GROW106721기호/17문서LOCAL_CAL25891기호/24문서DEV65234기호,학습4키/DEV2키의 작성자분할과관측전활성/완료어절 확정을 유지한다. DEV는 이미 B26에노출된 **개발탐색**이며 독립최종증거가아니다. null10문단제외/전체197846출력/EOS/비한글·공백을 유지한다. 새ZIP/CAL/TEST form·B10 HOLDOUT은열지않는다.

자원 본60초/512MiB,감사60초/512MiB,자식누적120초watchdog;GROW/DEV/입력고정·조건후보<=512/모델,트리최대8잎/깊이3/각관측자식>=512. NumPy 스레드1. GPU·외부모델·유료없음. 상한초과 RESOURCE_LIMIT. 일반오류수정은원본을보존하고동일조건/남은예산으로만한다. 결과에따라깊이/노드/자료/seed/문턱을바꾸지않는다.

## 실제 상태·공유·학습

기본K=(현재접두부u,관측된직전원문2문자)다. c2전체값과u의가역packed주소를쓴다. 주소ID 생성은라벨과무관한정확값색인이며빈도/모델학습은GROW만한다. 완료어절A=직전두번째/B=직전최신으로고정; source선택전체는아니다. 전체어절코드OR 요약을B26대로사용해단어내순서를잃는한계를공개한다.

공통BASE는B26의문자→직전1/2문자→현재u 평활에 **정확K빈도(α32)** 를추가한다. RECENT는(B,K),PAIR는(A,B,K)를같은α32로계층평활한다. 이K추가만의이득을관계공유로세지않는다.

분기후보는B26의B/A/UP/DOWN bit조건과길이조건을기본으로쓴다. CURRENT는B조건만,UNDIR는OR/AND/XOR및min/max길이다. 모든단일조건을넣고 JOINT에는 (1)같은원시종류 A 또는 B의 **각필드안에서인접한2bit**, (2)A/B같은좌표의쌍을등록한다. UNDIR는각종류의필드내인접쌍과OR/AND/XOR종류간같은좌표쌍을쓴다. 길이조건의쌍은없다.

LSB좌표canonical/TOKEN/SHUFFLE 필드구간은 [0,18),[18,23),[23,33),[33,37),[37,53),[53,58)로종성slot/length,중성slot/length,초성slot/length다. TOKEN은같은58bit분할을받지만그경계에음운의미가있다는주장은아니다. JAMO는독립68bitonehot의[0,19),[19,40),[40,68)구간이다. 후보수 CURRENT_SINGLE62/CURRENT_JOINT114/TRUE_SINGLE240/TRUE_JOINT402/SHUFFLE_JOINT402/TOKEN_JOINT402/JAMO_JOINT478/UNDIR_JOINT512. 같은최대잎/깊이/표본상한이고검색후보수/코드비/실사용량은서로달라공개한다.

Credit: 노드에서 실제 `I(Y;tuple|K)` GROW 개선bit를계산한다. score=`개선bit/(자식수-1)-log2(전체후보수)-log2(노드관측수)-1`. 양수최대score를고르고1e-9동률은등록순서첫후보다. 전역8잎상한을깊이우선순서로배정한다. 단독점수0인비트를후보쌍에서사전제외하지않는다. 3차이상관계는놓칠수있다.

Read/Write: y관측전tuple값으로유일한잎을읽는다. 분기가없거나DEV tuple경로가학습에없으면BASE. 분기후 **잎/K** 카운트를α32·BASE에한번평활한다. 한관측은한잎에한번기록한다. 중간노드평활은없다. GROW후분기/카운트동결,LOCAL_CAL의관측전 `관계−BASE` log2우도증거를u길이0~4별로누적하고10bitprior의γ로혼합을고정한다. DEV 정답으로선택/갱신하지않는다. 원시트리점수도공개한다.

Compose: 분기동결후4문서블록의잎/K 정수카운트를합쳐전체와정확일치. 재학습구조의임의합성없음. LegalOutput: 양의Unicode scalar+EOS분포에정규화카운트/부모평활/혼합을적용한다. 모든원문문자분모,양수/합1의대수·장부합/독립채점검증을유지한다.

## 사전 비교·판정

8트리와BASE/RECENT/PAIR,TRUE_JOINT의A/B질의교환SWAP을비교한다. UNDIR질의교환정확불변,sourceA실사용,선택tuple/노드·장부크기/gate/원시·혼합BPC/미노출층을공개한다.

입력관문 B26 동일:DEV>=20문서/2키/30000전체기호, GROW완료어절값에없는A/B 활성>=500곳/8문서/20새값,nonempty>=200. 미달 INCONCLUSIVE_INPUT_SAMPLE.

관계공유관문: TRUE_JOINT가BASE/RECENT/PAIR/CURRENT_SINGLE/CURRENT_JOINT/UNDIR_JOINT 중최저BPC보다>=.002 개선,문서bootstrap1000회(seed2801)95%하한>0;TRUE_SINGLE보다>=.002;CURRENT_JOINT보다미노출A/B층·nonempty각>=.005bit/위치;SHUFFLE/TOKEN/SWAP보다각>=.002전체BPC. 모두통과 RELATION_JOINT_SIGNAL_EXPLORATORY. CURRENT_JOINT대비양성이고일부층양성이면 LIMITED_SIGNAL,없으면NO_GAIN_IN_SCOPE. JAMO는별도독립학습대조로보고,GLIM우위/②완료판정은없다.

실행전source/contract/code/B26재사용parser·table·codec/B26감사참조/B27증거/encoder를잠근다. B26의모델을재학습하는것이아니라고정parser/정확Table/codec함수만재사용한다. 독립감사는별도stringstate·비트membership·Counter·조건부KL·K주소·모든선택분기·leaf카운트·확률/gate/Compose/문서CI/판정을검산한다. ①100%(4/4),②83%(5/6),③~⑥0%·대기·최종0%유지.
