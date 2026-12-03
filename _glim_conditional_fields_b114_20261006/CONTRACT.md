# B114 현재 단어 구조의 조건부 공동 출력 공유

전체GOAL 계속 요청의 별도 작은 CPU 단위다. 이전B113은 실제 발견·검사·검산·문맥집중 확인으로 next action을 바꾼 progress이며 닫힌bank의문턱/거리/호출기를늘리지 않는다. 원래목표는일반LM품질 또는총비용이점과동일조건Transformer초과다. 이번부품으로목표를대체하지 않는다.

LM장점은최근과거wholeword반복없이현재형성중인단어의구조로후속글자관측을공유하는것이다. canonical 현재글자필드 → 조건부공동출력카운트공유 → 기존lexical prior와결합 → 노출개발전체우도 → 새독립문서/총비용 → 통합/확대 → Transformer비교다.

이전F6의독립초중종head와달리C→V|C→T|C,V조건부chain이다. B36의최대16supportedFork중single1개,B59의고정fieldpair질량보존graph,B83의완료과거단어B.LAST와출력필드일치전역8계수와다르다. 2026-09-09문맥조건별완성후속글자count공유계보는이어지며현재partialword입력·전체JONGpartition·조건부chain·강한R_stageprior가이번변경이다. 조건partition자체를오류에서발견하는학습은없다. 범용조건부count·평활화모델이며새수학연산/세계최초/GLIM소유권을선언하지 않는다.

입력은B71 TRAIN_ROWS.npz doc/y와encoder,B111 core의읽기전용기존FIT-only Unicode R부품이다. A13={0,9,13,24,28,32,38,49,53,69,80,84,88}20694기호만R/field카운트학습. 기존노출B13={2,11,22,26,30,34,47,51,55,78,82,86,90}24040기호는freeze후단회개발채점. 전체원문은Unicode/EOS이며공백·비한글·빈word도모두분모에남긴다. protectedEVAL/B93/CAL/TEST/HOLDOUT/GPU/외부모델/teacher/새corpus/유료/봉인해제0. 새최종독립시험아니다.

State는R의과거문자2개/현재prefix/직전완료2word,현재prefix마지막글자의canonical58,각ctx의관측후속Han글자histogram이다. canonicalcodeword는CHO37/21,JUNG23/14,JONG0/23필드mask로실제선택값을분해한다. 학습embedding없고count주소와선택집합을쓰며일반배열은수치저장용이다.

active는현재prefix가nonempty이고직전emit문자가한글인경우이며현재정답은보지않는다. source는현재word의마지막이미관측된글자,완료과거word반복불필요. target가Han인사건만공유hist에Write. TRUEctx=sourceJONG전체mask(최대28),JAMO=동일jongindex(28),SHUFFLE=11172전역가역glyph순열seed11401후같은JONGmask,STATIC=고정0,TOKEN=exactsourcecanonicalcodeword. 출력chain은모든arm에서canonicalCHO/JUNG/JONG이며같은정보·identity의JAMO독립countfit을대조한다. TOKEN은더큰context공간이므로동일용량대조라고하지 않는다. SHUFFLE집단빈도는TRUE와다를수있으므로관측수를넘어완전용량일치로주장하지 않는다.

R은A전용Uniform/U/c1/c2/u/RECENT의1/16/16/32/32평활화,전체Unicode기호+EOS합법분포다. Read는같은정답관측전history의R_glyph,R_Han,R_C,R_CV질량을카운트정확합산으로구한다. 출력C/V/T를선택한다고R의history를중간에갱신하지 않는다. priorC=R_C/R_Han,priorV=R_CV/R_C,priorT=R_glyph/R_CV다.

ctx후속한글수N,초성수n_C,초중성수n_CV,완성음절수n_glyph로
P_C=(n_C+64priorC)/(N+64),P_V=(n_CV+64priorV)/(n_C+64),P_T=(n_glyph+64priorT)/(n_CV+64).
P_struct=R_Han*P_C*P_V*P_T. Q_Han=.5R_glyph+.5P_struct,비한글/EOS Q=R. 모든11172음절공동확률양수·Han총질량과비한글보존·ctx무관측R복귀다. prior와fallback을유지하는것이지활성Han의R공동분포를불변으로보존하는것은아니다. 글자미관측은Rprior로지원하며B111의finiteword지원0패널티와같지않다.

DIRECT대조는TRUE와같은ctx/histogram을그대로재사용하고P_direct=(R_Han*n_glyph+64R_glyph)/(N+64)를Q=.5R+.5P_direct로쓴다. chain3번평활화와1번joint평활화의통계적효과를분리하는대조이며평활강도의완전일치주장은없다. 새파라미터fit없고구조통계공유다.

Credit은사전고정ctx에서관측후glyphcount증가와C/CV합산으로조건부분포를바꾸는것이다. source조건·gate·tau·필드순서를자동선택하는학습은아니다. Compose는고정코덱/ctx별count덧셈만exact이며학습body나의미상태합성주장없다. LegalOutput은전체Unicode/EOS분포이고현재글자의조건부joint를보존한다. 혼합률0복귀와ctx무관측복귀를검사하며tau0을R복귀라고부르지 않는다. 미관측C/CV의조건부분포는Rprior로돌아간다. 종료EOS는R과동일하고R의양수global종료하한도유지한다.

모델/코덱/순열/부모freeze뒤B단회채점. 품질관문TRUE가R/STATIC/TOKEN/SHUFFLE/DIRECT각각전체BPC .002이상개선,13문서재표집2000회seed11402에서매회최강대조를고른bit이득95%구간하한>0. JAMO같으면canonical58고유품질주장없음. 새word분석은A전체word에없던Bword의모든기호사후분석층이며선택/gate입력이아니다. 문턱/seed/tau/gate/필드범위/활성조건은결과후수리하지 않는다. gate통과해도노출개발양성LIMITED_SIGNAL이며②완료나Transformer승리아니다.

독립Unicode감사는모든R카운트/ctxhist/CVT→CV→C→N·분해필드·24040관측확률/문서점수/CI/전체BPC를재구성한다. 고정최초32activehistory에서각arm11172전체분포를계산해Han총질량과비한글확률/정규화·미관측C/CVprior복귀도검사한다. 유한4글자상관fixture는jointchain과독립marginal곱이달라짐을보이며자연성공으로세지 않는다. MODELS/부모/코덱/순열hash불변·11172코덱왕복확인. 별도구현작성자는같은주agent이고단일기존레드팀읽기검토와구분한다.

MAIN30초+AUDIT30초누적60초CPU1thread256MiB,prettyUTF8JSON각64MiB,모든child실패포함WATCH누적. R전체후보11172열거를매observedrow하지않고정확한C/CV집계색인을써서계산하며그준비시간·최대메모리·파일크기를과금한다. main자원상한도달시자동재시작/증액/부분이어fit없음. 준비compile·레드팀·보고벽시계는별도고전체LM효율우위로읽지 않는다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%·전체GOAL활성유지.
