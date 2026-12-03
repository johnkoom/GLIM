# B45: 전역 residual 집계가 문맥별 source 관계를 상쇄하는가

2026-10-01. B44의현재상수계수family54,684개 비용미달 인증을 보존한다. 새로운공유학습기·원문성능실험이아닌원인분리읽기진단이다. LM경로:canonical부분주소로관측공유→문맥별다른관계의유지→짧은조건절차로저장/조회중복감소→별도문서예측개선. 이번은두번째연결의존재를검사하며뒤단계진도상승없음.

고정:기존B42innerFIT/innerSELECT문서,원래fullRECENT부모,output16,sourceFIRST/LAST/INNER2/length기존정의,bit입력/codec/원문/결과/기존학습기와모델불변. TRUE/CURRENT/SHUFFLE/TOKEN/JAMO 각각기존단일source feature모두를동일하게읽는다. 출력Fork마다두sourcegroup의fullFIT지원512각각인것만분석한다. 2source공동조건은검사하지않으며새bit위치·자연모델채택·CAL/DEV재채점없다. 기존SOURCE条件의의미를임의role로해석하지않는다.

문맥은관측전의실제u(진행중한글어절접두부)다. innerFIT문서를author키별정렬후id순짝홀로두반쪽,author분포유지·문서겹침0. parent는원래전체FIT로학습된동일부모이며그반쪽들의성능재현평가가아닌잔여Credit 비교다. 실제독립작성자전이를주장하지않는다. 각Fork의두반쪽에서prefix총지원64이상일때prefix셀을만들고,해당sourcebit0/1각각두반쪽모두32관측이상이어야분석한다. 이는원래모델선택min512를완화하는것이아니라표본진단의분리된localcell하한이다.

모든계수는같은잔여G/H의clip(G/(H+1),±1)이다. 각prefix에서difference d=theta1−theta0가두FIT반쪽에서같은sign이고양반쪽모두|d|≥0.05+1e−8이면stablecell로기록한다. 같은feature/Fork에stablepositive와stablenegativeprefix가모두있으면조건부source방향반전이다. rawgroup잔차만의sign반전을관계로부르지않고bit0/1차이를본다. prefix별장부를모델로확대/채택하지않는다.

innerSELECT에서는FITstable셀에서만방향과LL를읽는다. 방향확인에는bit0/1각각16관측이상별도하한;LL는이하한으로정답검열하지않고FIT활성prefix의전체target경로관측을사용한다. localsource+prefix계수 vs같은prefix만의계수 vs전역source계수를같은위치·부모·범위에서계산한다. 이는단일Fork의읽기진단값이며여러후보의gain을합쳐LM BPC로부르지않는다. 반드시반대방향prefix둘이SELECT지원/같은방향을모두유지하는지세고,노출개발SELECT를최종일반화로사용하지않는다.

합성context×source/XOR+잡음에서global G=0·local반대sign/LL개선, NULL·CONTEXT_ONLY(소스쓸모없음)·SINGLE_LAW(문맥반전없음)를대조한다. 이반례의일반적상호작용은B27과같은기존계보이며발명으로세지않는다. 실제source는canonical비트직접읽기이고정확u ID는문맥진단주소일뿐embedding아니다. B26/node-u 트리와이진단의차이는고정부모잔여Credit/독립문서반쪽의방향보존/기존모델불변이다.

자연판정:읽기전체AUDIT PASS와COUNT가있을때만사실로기록.반대stableprefix가아예없으면현단일source범위에서는관측없음; FIT에는있으나SELECT반대pair유지0이면전이근거미달;SELECT반대pair유지와local LL의global+context대비추가이득이같이있으면제한된문맥상호작용증거만남긴다. matched CURRENT/SHUFFLE/TOKEN/JAMO의동일결과를함께보고GLIM고유성·총비용우위·최종성능아님을명시한다.

CPU512MiB/thread1·smoke5초/main45초/audit60초,총120초실패포함.한도시중단·보존/조건·threshold·후보·seed사후증가없음. QUERYprefix개수에추가임의상한없음. independent Counter/문자열 source,별도group-sum식·statistic·coefficient·CELL/FORK요약/LL/반쪽문서·모든해시를검산한다. 비용은진단배열/파일/parent/feature/코덱/peak별도기록;속도이득주장없음. 코드/입력/계약동결후실행. GPU/외부모델/봉인/HOLDOUT미사용. ①100%,②83%,③~⑥0%대기/목표0%,goal활성.
