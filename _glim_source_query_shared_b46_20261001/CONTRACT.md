# B46: source-query 공유 부호계수의 합법 실행 부품

2026-10-01. 후보설계 GLIM_source_query_공유계수_B46_후보설계_2026-10-01.md를최종구체화한실행계약. LM경로:source와currentquery의canonical bit관계→문맥마다작용이반전되는한규칙→prefix별파라미터중복감소→문서밖품질/총비용. 순차②의공유계수/Read/Credit 연결필요조건이다. 자연자료·BPC·효율우위·독창성/GLIM고유성실험이아니다.

제공predicate B.LAST29×U.LAST29,실제canonical '가'=bit1/'거'=bit0을읽는다. sourceFIT['나가','너거'],SELECT['다가','라거'];queryFIT['마가','바거'],SELECT['사다가','하라거']. source/query전체값FIT-SELECT서로겹침0. packed58wordshift/mask/XOR,영단어source또는비한글/5글자초과query는무신호. query''는알려진length0/packed0경계이며 querybit0;word처럼해석하지않는다. source/query역할은제공됐으며검색/발견아니다.

각s/q 4cell에FIT5000,SELECT2000,합계20000/8000관측. 조건lawRELATION은samebit일때right90%/different10%,SOURCE_ONLY는s1 right90%,QUERY_ONLY는q1 right90%,NULL50%;모든count정수. KNOWN은RELATION의90/10부모가이미있는대조. 원래codeword codec rootFork0의right/left대표출력음절에관측을둔다. parent는root왼쪽/오른쪽질량각.49,각branch음절에는균등분배,한글총.98/바깥범주.02. 전체Unicode별출력의완성LM이아니다.

Credit G=Σphi*(t-b),H=Σphi²*b(1-b),v=clip(G/(H+1),±1). NONE/ROOT(phi1)/SOURCE_SIGN(1−2s)/QUERY_SIGN(1−2q)/RELATION_SIGN(same+1,different−1)/FREE4(각4cell자유계수)를FIT에서정하고SELECT전체codeword로그gain−cost로선택한다. 동률이면NONE,strictscore>0만채택한다.

비용:보정존재1bit+프로그램type3bit+predicate log2M(ROOT0,SOURCE M348,QUERY116,RELATION/FREE4 M696)+output log2Q(Q16)+parameter max(Dlog2(3)+log2N,D/2 log2N)+종료1bit. D=1(ROOT/SOURCE/QUERY/RELATION),FREE4 D=4;N20000. RELATION/FREE4같은predicate주소/프로그램header를한번만내며유일한차이는계수D다. 실제predicates검색을하지않고예정registry값을보수적으로과금한부품대조이며자연선택비용을확정하는것이아니다. logical floatpayload8/32B와공통codec/packed입력/metadata/모델·확률archive/peak를분리보고한다.

사전판정RELATION에서RELATION_SIGN선택·SOURCE/QUERY/ROOT미선택·FREE4와같은gain/전체probability이면서낮은계수비용이어야한다. SOURCE_ONLY는SOURCE_SIGN,QUERY_ONLY는QUERY_SIGN,NULL/KNOWN은NONE. missing source/invalidquery/zero계수parent복귀,emptyquery경계값,sourceflip/queryflip은부호반전,둘다flip불변,원래음절전체양수/정규화/point조회,root+childnested경로로그합,고정부모G/H/N가산Compose(+1합성후한번)을검사한다. 부품조건통과가자연이득/빠른실행/GLIM고유발명은아니다.

코드main/read helper는기존B34Codec을사용하고,audit는main/helper를import하지않고문자열bit/직접scalar count·독립cost/boolean leafmask를사용해全5case/전체모델계수·선택·probabilities·nested·inputstate/edge/Compose/flip를검산한다. synthetic지원/빈도/입력/비용사후튜닝없음. 실패는구현/예산/가설을구분하고원본보존.

CPU main10초+audit10초,실패포함총30초·256MiB/thread1. 입력·codebook/codec/기존source·계약/hash를동결한후실행. 자연FIT/CAL/DEV/HOLDOUT·외부모델·GPU·봉인실험미사용. ①100%,②83%,③~⑥0%대기/목표0%;goal활성유지.
