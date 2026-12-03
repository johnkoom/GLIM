# 글림 프레임 온라인 학습 — 새 문서 순차 재현

2026-09-17. glim-experiment의 작은 CPU 재현. 기본 GLIM_DEFAULT_GOAL.md 유지.
이전 _glim_stream_learning_20260917/CONTRACT.md의 State/Write/Compose/Read/Credit/LegalOutput,
계수/bit10·bit15/코드치환seed/온라인평가/6개대조/효과문턱을 그대로 사용한다.
입력평가분할만 바꾸며 새알고리즘이나하이퍼파라미터탐색이아니다.

warmup은 이전과 byte동일26문서32,355자/32,633사건. 기존TRAIN을 동일 stream-doc-98301|순서로
재구성한다. warm상태hash가이전 WARM_STATE.json과동일함을확인하고 새문서열기전에잠근다.
직전실험의평가중학습한FINAL_STATE는사용하지않는다.

새평가자료는 기존 NIKL_NEWSPAPER_2025_v1.0.zip/NIRW2500000001.json에서 추출한다.
query-compatibility의중복제외목록에그실험TEST를추가(이후relation-first/stream은기존TRAIN만사용).
기존파일은문서ID/정확문단중복제외용으로만읽고새모델점수선택에사용하지않는다.
문서내용SHA256=각문단UTF8길이uint64LE+문단bytes. seed stream-replication-98401: +내용hash,
SHA256정수mod5==0, 원천문서순서, 문서0<N<=8192, 완전문서로최소16384자/최대24576자.
기존문서·비공백정확문단중복제외. 모든역사적GLIM자료와의미노출까지보장하는것은아니다.
새평가원문은run의MODEL_LOCK작성후파싱. prepare는입력추출/hash용으로원천을읽는다.

평가각글자는자신의점수계산후에만LIVE장부에추가된다. 문서간학습장부유지/문단간문맥초기화.
이는고정학습모델held-out검사가아닌사전고정알고리즘의새문서prequential재현이다.
BASE_LIVE/BASE_FROZEN/TRUE_LIVE/TRUE_FROZEN/SHUFFLE_LIVE/TRUE_FIXED_CREDIT 6방식유지.
흐름양성: TRUE_LIVE가TRUE_FROZEN보다>=.01BPC개선.
비트추가양성: TRUE_LIVE가BASE_LIVE 및SHUFFLE_LIVE보다각각>=.01BPC개선.
credit추가양성: TRUE_LIVE가TRUE_FIXED_CREDIT보다>=.005BPC개선.
모든점수/EOS/문서별효과/원문전후반/장부크기/시간/메모리보고. 사후조정없음.
SHUFFLE은1개고정seed이며TRUE와분기빈도상이하다는한계유지. 동결은추가학습량이다름.

준비30초512MiB,실행90초256MiB,독립감사90초256MiB,오류포함child누적240초watchdog.
독립감사는이전독립Counter/Unicode참조재생을새문서에적용하고중복/입력/코드hash추가검증.
원본보존/GPU·외부모델·봉인재실행없음. ②83%(5/6),③~⑥0%대기.
단일새순차평가양성만으로관계알고리즘통합·구조고유효율을완료처리하지않는다.
