# B43: 고정 source family의 관계 보정 상한

2026-10-01. B42 전수coverage 독립검산이종결돼 TRUE47120 joint의원래FIT계수/SELECT비용초과0을확정했다. 작은 source조건에 관계가부족한지,계수추정이약한지구분하는 새읽기진단이다.

LM이점:canonical부분조건으로 단어·문맥의관계사례를공유해 같은조건저장/조회중복을줄이고 문서밖예측에기여하는가. 순차②의 source→관계증거연결을검사한다. 답을알고계수를정하는oracle는배포학습기·자연성능양성이아니다. 최종목표범위유지.

B42 TRUE1190 source조건/FIT지원min512/output16/pair최대2/고정RECENT확률/±1logit/기존전체계수·주소비용/기존문서분할을그대로읽는다. 기존MODEL/RESULT/INNER_SELECTION/coverage/ranks/gates는불변이며CAL/DEV채점·새규칙채택없음. SINGLE 및47120적격joint의 모든경로이득상한을독립문서innerSELECT에서계산한다. SELECT에서새배포계수를추정하지않는다.

각SELECT group/Fork의log우도이득 L(v)=sum[t*v-log(1-b+b*exp(v))], v∈[-1,1], G=sum(t-b). L(0)=0이고 L''(v)=-sum[p_v(1-p_v)]. b∈(0,1)이므로 각항의구간최소곡률은양끝 p_-와p_+의작은분산이며 K=sum(min(p_-(1-p_-),p_+(1-p_+))). 따라서 L(v)≤Gv-0.5Kv². clip(G/K,±1)에서얻는U는최적이득의상한이다;비어있는group은0. K≥exp(-1)H도검산한다. pair전체target경로의정확logratio가각Forkgain합이라는기존독립검산을인용해 U를더한다. Fork별 FIT 미관측group은 원래처럼theta0으로고정하고상한기여도0으로둔다. 합집합group의미관측Fork계수도비용은원래대로전체과금한다.

사전고정: 모든single/pair의상한·penalty·양성/음성수를검사. 양성상한은가능성열림일뿐실제이득아니다. 모든상한미달일때만 이조건/±1범위에서oracle도비용을못넘는필요조건반증이다. 상한순위joint상위8개만같은SELECT답을알려준1차원concave oracle계수를경계검사/이분법50회로구해 실제oraclegain≤U를진단한다. 이는최적계수존재예·원래계수의손실진단이며성공문턱통과·일반화·학습가능성증거가아니다. 나머지상한양성규칙의exact최적성을확정하지않고 후보수를늘리지않는다.

대조/검증:작은고정합성부모·NULL·약한법칙에서101grid전부≤상한,최적화derivative/경계/상한을독립densegrid와대조. 자연main은B42코어표본을읽지만audit는main/core를import하지않고 독립Counter/문자열부모/조건/관측을복구한다. K는독립algebra비율식, U는분기별closedform(.5G²/K 또는|G|-.5K),selector지원/cost/모든archive/원래코드hash·oracle8개를검산한다. 전체LM동일조건대조는B42의TRUE/SHUFFLE/TOKEN/JAMO/CURRENT/ROOT를인용하며 이oracle만으로고유성주장없음.

CPU thread1·512MiB·smoke5초/main20초/audit30초 누적55초 실패포함. 각한도에닿으면중단·보존하고oracle수/계수범위/후보/문턱변경없음. WATCH55초에누적상한. 원래B42+후속110.098048초는별도보존. GPU/외부모델/봉인/최종HOLDOUT미사용. 새코드·계약·입력hash고정후실행한다.①100%,②83%,③~⑥0%대기;목표0%,goal활성.
