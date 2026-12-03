# B110 문맥별 기억분기의 자연 연결 계약

사용자의 전체 GOAL 계속 요청에 따라 기존 TRAIN만 사용하는 작은 CPU 자연 연결 검사를 구현·실행·감사한다. 원래 목표는 유지하며 이번 부분 품질을 Transformer 초과로 세지 않는다. glim-experiment와 기본 GOAL의 GPU/외부모델/보호자료/B93 EVAL 금지는 유지한다.

LM 장점: 글림주소/필드조건으로 서로다른관측의후속분포를조건부공유하여새문맥에서전체예측이좋아지는가. 로드맵: 가역입력·혼합어절필드 → 실제과거두chunk → FIT후속관계분기 → 독립FIT문서가지치기 → 동결새입력읽기 → 전체원문개발품질 → 이후새문서/총비용/통합 → Transformer 비교.

입력은 glim_encoder.py, 기존 B71 TRAIN_ROWS.npz(doc,y만), B77 TRAIN_RECORDS.json(doc,pos,w,d만)이다. MODEL/기존lp/source후보/PARENTS/EVAL/CAL/TEST/HOLDOUT/새corpus는사용하지않는다. 물리적TRAIN파일에는 A/B가 함께 있으며 읽을수있지만 학습통계/조건/선택에B의사건을사용하지않는다. 학습의통계적역할과물리적파일IO를구분한다.

A13doc={0,9,13,24,28,32,38,49,53,69,80,84,88}, B13doc={2,11,22,26,30,34,47,51,55,78,82,86,90}. 모든chunk와실제공백/EOS를보존하며 A4718행20694기호/B5664행24040기호다. 원본TRAIN_ROWS에서chunk/pos/직전두chunk/문서시작을재생한다. strict한글sources와다른문맥3402행을이번모든대조에공통교체한다. 그교체이득자체를조건학습기효과로세지않는다.

단어주소는한글문자마다G/canonical58, 다른Unicode scalar마다U/codepoint다. 혼합어절의한글도비트주소를유지한다. 가장자리글자가한글이면field mask를조회하고그외는missing이다. PRESENT/LENGTH/EXACT/HAN/절대필드/상대필드조건은현재입력으로만계산한다. 의미embedding은없으며NumPy의count/logloss배열은통계계산이다.

R은새로 A로만학습한 고정COUNT다: 전체Unicode scalar+EOS uniform, U alpha1/c1 alpha16/c2 alpha16/현재어절prefix alpha32/최근완료어절+prefix alpha32. prefix/RECENT는과거chunk2개이상·현재순한글prefix길이4이하에서만활성이고코퍼스Growing suffix/재귀CTW 혼합이아니다. R 카운트는평가중불변이며raw과거입력state만변한다. 실제word+실제boundary의순차char공동확률을log로구한다. Uniform과각정규화Dirichlet행의혼합이므로char합1이며전scalar의고정하한 epsilon>0이다. 어절종료하한과EOS하한을따로확인한다.

R의epsilon은 U/c1/c2/u/RECENT 각최대count에대해uniform×각 alpha/(Nmax+alpha)의곱이다. 모든위치에서EOS확률>=epsilon이므로어절/문서가거의확실히종료한다. Q=.5R+.5M이므로빈어절+EOS의확률>=.5epsilon이고chunk단위문서종료도거의확실하다. 모든관측M atom은whitespace를포함하지않는어절과실제Whitespace/EOS의합법공동사건이다. 유한M이정규화돼Q도합1이다. 미등록어절은 logR+log.5로보존하고긴어절의exp underflow를logaddexp로피한다.

State/Write/Compose/Read/Credit/LegalOutput: 현재두chunk조건의유한트리와각노드전체후속공동카운트. Word/경계atom은full A관측3231종이며128literal제한없다. 초성/중성/종성이같다고후속을강제로합치지않는다. Read는정답전과거조건으로한잎을고른다. M_leaf=(n_leaf+64 M_root)/(N_leaf+64),alpha=.5 고정이다. 카운트합성은이미고정된트리에서만exact하며독립학습트리를합치지는않는다.

구조학습은 A내부7doc(정렬A의짝수위치) INNER_FIT에서부모와root/잎을적합하여만든다. 다른A6doc INNER_VALID에서bottom-up으로부모잎과서브트리의공동예측손실을비교한다. 동일하거나나쁜분기는가지치기하고관측없는가지도제거한다. 그후선택된조건/구조는고정하고 A전체에서root/잎카운트만다시채운다. A내부선택도공식시험이아닌학습절차다. B의조건/표본/점수로구조를수리하지않는다. INNER_FIT_STATE와INNER_FREEZE는inner검사전에저장한다. 최종MODEL/PARENT freeze후B단회채점이다.

대조는 R/ROOT/SOURCE_EXACT/CONTEXT_EXACT/ADDITIVE_EXACT/PAIR_EXACT/LEXICAL_TREE/ABSOLUTE_TREE/RELATIVE_TREE. 모든모델이같은실제문맥/전체원문/전체후속공간/R을받는다. exact표는용량이더크거나작을수있어동일파라미터비교가아니다. 표현기여의첫질문은상대조건대절대조건/lexical이다. 독립JAMO/TOKEN/SHUFFLE는이번자연실험에없어canonical58고유효과는주장하지않는다.

트리3arm 동일depth5/leaves32/global조건pool256/min자식2/depth2미리보기다. 원문공동로그손실로두단계서브트리전체를채택한다. pool은INNER_FIT 입력만으로한번생성한다. SPLIT평가상한모델당500000/전체1500000, 넘으면중단하고재시작하지않는다. subset은정수bitset,조건행마스크256개약(행수/8)payload씩. loss cache8192항목은bitsetkey+scalar만(최대4718bit key 약590B), one cache4096은bitsetkey+최선condition+2subset만. dense3231카운트/행확률/indices는호출의임시배열이며cache에남기지않는다. 예상캐시payload 상한약32MiB를계산근거로보고하며실제객체·codec·부모·NumPy임시·원본JSON을합친WATCH512MiB가최종하드한도다. 이계산은Python전체peak의증명이아니다.

각트리self-contained compact주소/카운트/조건/trace/metadata는8MiB이하. MODEL전체/PARENT공통/학습cache/peak/파일bytes를별도로보고한다. exact표도같은출력scope와선언한총memory제한을받으며quality를희생해사전을자르지않는다. 부모/전체모델각64MiB파일상한을적용한다. 동일품질의효율측정으로쓰지않는다.

CPU1thread main90초/audit30초/실패포함총120초,peakworking/private/pagefile512MiB. encoderimport·부모/6표+3트리·inner선택·fullA재집계·freeze·B평가·저장·감사가포함된다. 준비코드/문법/hash/보고작성벽시계는별도다. 시간/메모리실패는자연성능실패가아니다. 새GPU/teacher/유료자원0. 자동반복·B를본설정변경0.

주관문 RELATIVE가사전고정전체강한대조모두보다전체원문손실낮음,새source/newpair에서ABSOLUTE보다개선,문서재표집시최강대조를매회다시고른95%구간하한>0. 수치같음을성공으로세지않기위해점차문턱1e-8bit,seed11003/2000회고정이다. 표본/적용범위를기록하고새독립문서성공으로올리지않는다. 부품수치와실행WATCH PASS를구분한다.

독립감사는원시Unicode에서A/inner카운트·현재문맥·필드조건·정규화/종료하한·전체chunk우도·후속카운트·inner가지치기결정·fullA재집계·정확표·모델불변·문서CI/관문을재계산한다.11172canonical와mixed단어roundtrip,긴어절logunderflow규칙도확인한다. 실험학습함수를재실행하지않는다.

지난goal턴은진행: B109 실제learner/합성실행/독립감사가완료되고다음실제문맥불일치가확인됐다. 전체목표를축소하지않는다. 단계①100%/②83%(5/6),③~⑥0%대기/최종목표0%활성유지. B가통과해도새독립문서/GLIM고유효과/총비용/TF미검증은남는다.

실행전대조보강: ABSOLUTE의절대값pool은RELATIVE에서상대조건12개만제거한같은조건목록이다. 상대조건제거로low-frequency절대값12개가대신들어오는혼입을막는다. Unicode scalar 합법범위를전TRAIN 원시배열에서검사한다.
