# 흐름에서 비트 문맥 분기 선택 학습 — 2026-09-18

glim-experiment CPU부품진단. GLIM_DEFAULT_GOAL.md 유지. 이전 stream 실험의 관계빈도/정규화
확률식/분기별누적우도credit는보존하고 고정(older10,newer15)주소를학습선택으로바꾼다.
고정후보간과거예측성적경쟁이며 무제한새규칙생성/새수학발명으로주장하지않는다.

후보: canonical11172코드에서0/1이모두존재하는bit위치만사용. 모든older/newer위치쌍을
SHA256(route-pair-98502|i,j)순으로정렬. 기존(10,15)를index0, 나머지앞63쌍을추가해64후보.
TRUE/SHUFFLE에동일bit쌍목록, SHUFFLE코드치환은stream-code-98302| 그대로.
각후보4분기출력Counter/4누적우도credit를각각보유한다. BASE통계와HH전체prior는공유.
각후보의예측/관측후업데이트는stream_learning_20260917의식과같다.
후보선택score=지금까지실제관측전예측의BASE대비누적추가bits. 초기0,BASE후보score0.
각문서시작전에최소score후보선택, 동률1e-9안에서는BASE우선후낮은index.
선택주소는문서중고정하되그주소출력통계/credit는각글자채점후갱신한다. 문서끝후다음주소선택.
현재문서정답으로현재문서주소를재선택하지않으며결과후후보/seed/주기를바꾸지않는다.
이는예측오차가어느비트관계를쓸지바꾸는학습이다. bit당분기구조변경은아니다.

warm은기존stream실험과동일26문서32,355자/32,633사건. 기존TRAIN의고정문서순서.
새TEST는stream_replication제외목록에그TEST도추가해추출. 같은NIKL원천member/hash,
문서내용hash seed learned-routes-98501:,mod5=0,문서순서/0<N<=8192/최소16384최대24576자.
기존문서/비공백정확문단제외. 이전파일은중복제외용읽기. MODEL_LOCK후새TEST파싱.
원문/EOS/비한글/미등록출력포함. 미래글자도착전확률로채점후에만학습하는prequential계약.
한글58bit프레임완성때갱신, 문단마다문맥초기화. 단어/구절의미학습·속도우위주장아님.

비교 BASE / FIXED_TRUE(index0) / ADAPT_TRUE / LOCK_TRUE(warm직후승자고정,통계는계속학습)
/ ADAPT_SHUFFLE. 다섯방식동일원문/평가순서/BASE장부. TRUE와SHUFFLE는동일64후보탐색예산.
주채택부품신호: ADAPT_TRUE가BASE/FIXED_TRUE/ADAPT_SHUFFLE보다각각>=.01BPC개선.
추가선택갱신효과: ADAPT_TRUE가LOCK_TRUE보다>=.005개선. 두판정별도.
효과미달은NO_GAIN_IN_SCOPE,작은양성별도보존. 문서별/주소변경/후보경쟁비용/총상태크기보고.
FIXED대비64후보추가비용이있으므로같은총저장예산우위가아니다. SHUFFLE빈도분포는TRUE와다름.

준비30초512MiB/실행90초256MiB/감사90초256MiB,오류포함child누적240초watchdog.
후보全예측binary trace를남겨독립원문Counter/Unicodebit주소/양수확률식으로검산한다.
warm/final候補카운트·credit·누적점수/문서전선택/최종5방식점수/중복/보호hash확인.
framecodec왕복과미래문서주소선택의과거제약기록. GPU/외부모델/봉인재실행없음.
②83%(5/6),③~⑥0%대기. 이번1개새순차검사만으로주요채택/전체구조소유권완료처리하지않는다.
