# B112 변수 접두부와 학습된 literal 끝부분: TRAIN_A 프로그램 발견 계약

전체GOAL 계속 요청 범위에서이전B111의새joint3955/M지원0이라는관측이바꾼후속작업이다. 지난완료goal턴은실제학습/감사/지원손실분해/기록으로progress다. B111재학습·설정수리·같은DEV품질반복은하지않는다. 목표는일반LM에서canonical관계학습알고리즘의품질/총비용이점과Transformer직접비교이며이번규칙발견완료로대체하지않는다.

LM 기대장점: 전체관측어절을등록하는장부를넘어, 다른어간에서도 같은출력조립을공유할수있는후보를배운다. causal로드맵은canonical 가역word주소 → source/후속 관측에서variable-prefix/literal-tail프로그램발견 → 이후문맥별호출과NONE/실제joint우도학습 → 새stem/문서품질 → 총비용/통합/확대 → Transformer비교다. 이번검사는첫화살표의프로그램출생과실행감사만이며호출확률학습/전체품질검사는아니다.

입력: glim_encoder.py, B71 TRAIN_ROWS.npz의doc/y, B77 TRAIN_RECORDS.json의doc/pos/w/d만. A={0,9,13,24,28,32,38,49,53,69,80,84,88}13doc/4718사건/20694기호. 물리적TRAIN파일은A/B함께있지만통계/발견/선택에는A만쓴다. B/기존EVAL/CAL/TEST/HOLDOUT/다른부모/기존program-bank/teacher/GPU/유료/새corpus/봉인해제0. source는실제직전8chunk이며empty/nonHan도거리에서보존하고프로그램재료에서만기권한다. strict-Han8개를건너뛰며모으는B90/91과다르다는입력차이를단독새문법효과로세지않는다.

변경이유와과거경계: B90은FIRST/LAST한glyph필드의from→상수to문법, B91은FIELD/SPLICE값을현재다른source에서얻는donor문법이었다. B112는자료에서old_tail/new_tail둘다literal코드워드span으로추출하며새단어에서donor없어도실행한다. 한글1코드워드→1코드워드치환만인후보는선행계열반복범위라선택모델에서제외하고원시지원수만대조기록한다. 길이변화또는span길이2이상의프로그램만이번확장후보로선택한다. literalspan도부분경계/단어연관규칙이라는범용계보가있으며신규수학연산/세계최초/58비트고유성을선언하지않는다.

영구감사38/39의최대공통prefix경계오류를반영해최대경계하나만선택하지않는다. old/new tail각<=4, 변수prefix>=1, source/target총길이<=32조건을만족하는모든같은prefix경계를보존한다. lexical표현을지우거나독립bit출력확률을곱하지않는다. 기존suffix/cache/HCTW/DCL/ELCC/AREM/BCTM을재학습하지않는다. 여기서tail은source word의관측끝부분을검사하는유한rewrite프로그램이며과거시퀀스suffix-state조건부LM이나recursivecache상태가아니다. 새prefix트리/CTW상태/quotient/e-graph/교사모델없음.

State는canonical58음절정수열(old_tail,new_tail)과doc/pos/sourcepos/distance/keep/stem/target/boundary증거장부다. 조건은source가old_tail로끝나고variableprefix가비어있지않으며길이한도를만족하는것이다. 원시source/target는둘다순한글·copy가아닌경우에만문법발견한다. 이조건으로전체LM목표를한글변형문제로축소하지않으며추후전체위치에R/NONE를유지해야한다.

Write는관측후target로가능한경계를추출한다. source거리별descriptor를합치되각witness의실제거리와sourcepos는보존한다. support는고유(doc,pos)사건>=2,서로다른doc>=2,서로다른variable-prefix값>=2다. 다중source/경계가같은사건을설명해도독립사건으로중복계수하지않는다. 이것은관계지지후보필터이며의미/형태소인과증명이아니다. Rawmax20000프로그램/200000witness,넘으면종료재시작없음. 지원사건수내림차순,old/newUnicode문자열사전순동률,최대64개. support/cap/문법은결과전고정하며수리하지않는다.

Compose/Read는현재sourcecanonical열의prefix를변수로복사하고FIT에서배운new_tailcanonical열을붙인다. codeword frame전체를보존해모든출력이합법음절이다. 최대word32/oldnew각4,sourceprefix없음/틀린tail/너무긴output은기권한다. 글자내부field비트연산의추가효과나처리량은미검증이다. 주소정체성·가역span조립을사용하며일반Unicode프로그램도동일출력을모사할수있다. COPY와같은출력인old=new는등록하지않는다.

Credit은이번에는발견지원/후보선택뿐이다. 문맥별프로그램호출/확률/미분학습기는구현하지않는다. 이번MODEL은실행가능한후보bank이며LM분포/완성뇌아니다. LegalOutput의word-level합법성만검사하고확률정규화/EOS종료/전체joint분포를통과했다고말하지않는다. 이후Q계약에는전체R/NONE·COPY·강한전단어대조·오답후보·duplicateoutput합산·실제boundary/EOS·적격범위·총비용·구조제거대조가필요하다.

main20초/audit10초/실패포함누적30초·CPU1thread·256MiB·실제JSON각32MiB. 준비compile/report/review벽시계는별도. cap/time/memoryhit면main재시작/증액없음. 공정독립검산은rawUnicode원문에서모든경계/과거chunk/프로그램/witness/support/rank를다시생성하고Native결과와문자열조립결과를대조한다. 11172왕복·missing/wrongtail·관측에없는syntheticstem으로실행가능성검사한다. 합성출력생성을자연전이/품질로세지않는다. 모델/장부freeze불변검사한다.

단일레드팀 /root/glim_stage2_redteam_replacement 는이번GOAL계속요청후usage_limit오류로실제B112검토를완료하지못했다. 새agent를만들거나레드팀PASS로대체하지않는다. 원시실험B90/91/95·영구감사F6/16/17/19/38/39를주agent가읽었으며별도Unicode검산구현은동일작성자의독립구현이다. 독립agent검토완료라고부르지않는다. 검토미완료를기록하고승인된작은CPU입력/프로그램발견과기계검산을진행한다.

등록판정: supported_programs>0이면SUPPORTED_LITERAL_TAIL_PROGRAMS_FOUND,0이면NO_SUPPORTED_LITERAL_TAIL_PROGRAM_IN_SCOPE. support가양성이어도전체LM품질/자연전이/semantic발명/ownership/속도/Transformer성공이아니다. bank양성이면다음질문은target-blind문맥호출을학습해전체R/COPY/정확표를이기는가다. 후보0이면그범위의프로그램출생실패로닫고seed/문턱늘리기없음.

단계①100%(4/4),②83%(5/6),③~⑥0%대기·최종0%활성유지. 목적은원래전체GOAL이며이번부분결과로완료표시하지않는다.
