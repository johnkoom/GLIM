# B29 순서보존 상태와 위치있는 부분조건의 자연 예측

2026-10-01 실행 전 계약. LM 이점 가설은 `코드워드 경계·순서 보존 → 과거 단어를 필요할 때 구별 → 출력 증거로 위치있는부분조건 공유 → 강한 기존최근기억 대비 추가 원문 예측정보`다. 표현의복구와예측이득을따로판정한다.

입력 B25 FIT 문자열원문106문서/197846출력기호,원문해시d170a7e4fe14e809ac404f247f4db6f40321e2284efa942fd34b2dc3bc3bf299. B26 동일 GROW65문서106721/LOCAL_CAL17문서25891/DEV24문서65234,작성자4/2분리. DEV는이미노출된개발탐색. null10문단제외,모든원문/EOS분모유지. 새ZIP/CAL/TEST form·B10 HOLDOUT·GPU·외부모델·유료없음.

CPU 본60초/512MiB·감사60초/512MiB·누적120초watchdog. 모델8개/최대후보812/최대8잎/깊이3/관측자식>=512/전체입력고정. NumPy thread1. 종료/상한초과는RESOURCE_LIMIT,사후노브/자료/문턱확대없음.

## State와표현검증

완료어절의상태는 `(음절수n, W=순차58bit연결)`이다. append는 `W=(W<<58)|code`;n을증가한다. 공백을본뒤에만A/B를확정하고,미완성접두부는관측된glyph만가지며활성은B25/B26를따른다. 고정58bit와n이앞쪽0bit·글자순서·경계를보존해야한다. 모든canonical11172code가고유/가역,모든GROW완료어절이왕복하고서로다른전체값의State충돌0,자연같은glyph다중집합29묶음의모든서로다른단어State구별을필요조건으로한다. 제조한가나다/다나가OR동률을구별하고잘못된길이/overflow/미등록0frame을거절한다. 합법적인다른glyph로바꾼편집은유효한새문자열이므로위변조검출을주장하지않는다.

State payload는n의4byteheader와ceil(58n/8) big-endianbytes로저장한다. GROW/전체wordcache의payload/UTF8대조/Python-object비/최대어절길이/전체processpeak를공개한다. 전체bit사건전치나HCTW Writer를재실행하지않는다. Read는fullW에서FIRST/LAST frame을bitshift로추출한다. 부분query의충돌량도집계하며전체State가가역이어도FIRST/LAST만으로모든단어가구별된다고주장하지않는다.

## 기준·학습·출력

기본BASE/RECENT/PAIR는B26와정확히같은정수카운트/평활이며새K표를추가하지않는다. 같은DEV의BPC를B26원시결과와재현검증한다. 모든관계트리의 **부모분포는RECENT** 로고정한다. 후보실패/미지원경로면그RECENT로돌아간다. 추가모델이개발문서에서자동으로항상기준보다좋다는보증은아니며실측손실로판정한다.

트리Credit의조건K=(현재u,직전2원문문자)는B28와같지만공통기본K빈도추가는없다. GROW의I(Y;tuple|K),자식수/후보수/관측수비용을내는B28 score를그대로쓴다. 이GROW목적은RECENT가설명한정보까지포함할수있으므로,LOCAL_CAL에서RECENT대비 **관측전예측증거** 가양성인지별도사용gate로검사한다. 분기/잎카운트동결후u길이0~4의증거와prior10bit의γ를고정해DEV에서혼합한다. 잎/K카운트는α32·RECENT에한번평활,중간노드평활없음. 한관측은한잎에한번.

조건열은B.FIRST/B.LAST/A.FIRST/A.LAST의LSB bit와B/A길이<=1/2/3/4다. CURRENT는B두위치만. UNDIR는FIRST/LAST 각각A|B/A^B와min/max길이로대칭이다. JOINT 등록쌍은 (1)같은위치·종류의필드내인접bit (2)A/B같은위치·좌표쌍 (3)같은source의FIRST/LAST같은좌표쌍이다. 모든쌍은사전등록하며단독0정보로제외하지않는다.

canonical/TOKEN/SHUFFLE 필드구간[0,18),[18,23),[23,33),[33,37),[37,53),[53,58),JAMO독립68bit의[0,19),[19,40),[40,68). 후보 CURRENT_SINGLE120/CURRENT_JOINT282/TRUE_SINGLE240/TRUE_JOINT680/SHUFFLE/TOKEN680/JAMO812/UNDIR680. UNDIR의2종류OR/XOR로같은좌표정보를보존하며AND는OR/XOR에서재현가능하지만독립조건으로제공하지않는다. 같은잎/깊이예산이고후보수/표현길이차이공개.

SHUFFLE seed2601,TOKEN seed2602,JAMO one-hot은B26 codebook를사용하지만분기는독립학습한다.각source의codebook폭58/68과전체word순서를유지해반드시동일글자정보를전달한다. 출처교환SWAP/UNDIR교환불변성검사. LegalOutput는Unicode scalar+EOS의양의정상화분포;모든원문문자/공백/줄바꿈/EOS 채점. Compose는분기동결후4블록잎/K정수카운트합산만.

## 사전관문

입력관문 B28와동일 DEV20문서/2키/30000출력,미노출A/B활성500/8문서/20값,nonempty200이상. 부족INCONCLUSIVE_INPUT_SAMPLE. 표현필요조건미달IMPLEMENTATION_MISMATCH.

관계관문 TRUE_JOINT가BASE/RECENT/PAIR/CURRENT_SINGLE/CURRENT_JOINT/UNDIR_JOINT의최저보다>=.002전체BPC,bootstrap1000(seed2901)문서95%하한>0,TRUE_SINGLE보다>=.002,CURRENT_JOINT대비미노출A/B·nonempty각>=.005bit/위치,SHUFFLE/TOKEN/SWAP각>=.002전체. 모두RELATION_ORDERED_SIGNAL_EXPLORATORY. 일부CURRENT_JOINT대비양성/층양성이면LIMITED_SIGNAL,없으면NO_GAIN_IN_SCOPE. JAMO차이별도,GLIM고유성/②완료판정없음.

원문/계약/코드/encoder/재사용B26 parser-table,B28 learner-predictor/독립참조/과거증거를잠근다. 독립감사는stringframe/직접단어FIRST/LAST/Counter/조건부KL에서전체State/부분query/모든선택분기/부모RECENT/확률/gate/Compose/문서CI/판정검산.①100%,②83%,③~⑥0%·대기/최종0%유지.
