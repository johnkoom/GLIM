# B111 입력 기반 후보예약: 제한된 문맥 분기 계약

전체 GOAL 계속 요청 범위의 별도 작은 CPU 단위다. B110은 SEARCH_CAP로 닫았고 재시작/상한증가/부분이어학습하지 않는다. 지난 goal턴은 실제 실행·중단 감사·입력분할 수치로 다음 행동이 변경돼 progress다. 전체 목표를 유지한다.

LM 장점은 드문 단어·새 문맥에서 함께 기록할 관측과 읽기 경로를 학습해 전체 원문 예측을 개선하는 것이다. 로드맵은 canonical 가역주소/필드 → 문맥별 관계 기억 → 학습내 별도문서 가지치기 → 전체 개발 품질 → 새독립문서/총비용 → 통합/확대 → Transformer 비교다.

변경은 노드 입력 기반 조건예약·계산량상한·완성arm즉시저장이다. 통계나 출력목표를 바꾸지 않는다. frozen 카운트의 조회사전은 읽기 시작 시 컴파일하여 반복적인 dict 생성만 제거하며 확률동치 감사를 수행한다. 입력 row subset bitset은 canonical 문자비트와 별개의 탐색용 색인이고, 그 빠름을 canonical 고유효과로 부르지 않는다.

B110과 같은 B71 TRAIN_ROWS doc/y, B77 TRAIN_RECORDS doc/pos/w/d, encoder를 사용한다. A13문서4718사건20694기호, B13문서5664사건24040기호이며 이미 노출된 TRAIN 개발 분할이다. A내 INNER_FIT7문서2664사건/11751기호에서 구조를 만들고 INNER_VALID6문서2054사건/8943기호에서 가지치기한다. 실제직전두chunk/빈chunk/비한글/공백/EOS를 포함한다. 기존 lp/source 후보/부모/평가 자료를 학습에 쓰지 않는다. 물리적TRAIN 파일은 A/B 함께 읽지만 B 후속·입력조건을 학습 선택에 쓰지 않는다.

State/Write/Compose/Read/Credit/LegalOutput은 B110 계약과 같다. 한글문자마다G/canonical58, 비한글문자마다U/codepoint를 보존한 가역어절주소다. FIELDS CHO37/21,JUNG23/14,JONG0/23. 고정트리에서 입력조건으로 원관측을 나누고 전체 후속어절·실제경계 공동카운트를 기록한다. 분기선택과 가지치기가 학습이며 scalar/count는 통계값이다. 의미 embedding이나 전체0/1 논리만의 학습 주장은 없다.

새 A 전용 Unicode COUNT 부모R(Uniform/U/c1/c2/u/RECENT), 전체A3231 atom root, tau64/alpha.5, M_leaf=(counts+64 M_root)/(N+64), Q=.5R+.5M 유지. 전체Unicode scalar+EOS 정규화 및 양의 종료하한, 긴미등록어절 logfallback, 동일합법공동공간을 감사한다. INNER 부모는 INNER_FIT만, 구조확정 뒤 fullA 카운트 재집계, 최종freeze 후 B단회 채점이다.

조건pool은 기존 LEX68/ABS244/REL256 상한이며 A INNER_FIT 입력으로만 만든다. 각 node mask에서 입력의 min(yes,no) 높은순, 동률기존predicate index 순으로 사전 예약한다. common lexical은 role별 PRESENT/HAN/LENGTH/EXACT 각1개로 최대8개. common 절대필드는 role2×FIRST/LAST2×CHO/JUNG/JONG3 각1개로 최대12개. 공통예약에서 minchild2 미달과 동일관측partition은 먼저 예약한 조건을 대표로 고르고, 해당 group의 다음 ranked후보로 대표를 선택한다. 예약group 밖으로 빈자리를 채우지 않는다. ABS 공통20은 REL에서 관계조건만 제거한 같음이며 LEX는 그중 lexical8이다. 모든예약은 후속정답·single loss gain을 쓰지 않는다. 동일FIT partition이 새입력에서 조건동치라는 주장은 하지 않는다.

REL은 공통조건 뒤에 상대조건12개중 minchild2를만족하는 모든조건을 추가한다. 공통조건과FIT partition이 같아도 상대조건을 제거하지 않는다. 같은정보의관계조건끼리도대표를강제하지않는다. 이예약은 관계조건을 고려할기회를남기는것이지항상선택하거나 모든XOR를보존한다는보장이아니다. 모든arm은 후보순서에서 먼저본조건을 손실동률대표로 유지한다. 추가관계의 가용성·용량변경 효과를 canonical고유품질로 올리지 않는다. LEX/ABS 탐색자유도축소를 명시하고 강한 SOURCE/CONTEXT/PAIR/ADDITIVE/R/ROOT 대조를 유지한다. 자연JAMO/TOKEN/SHUFFLE 대조는없어 ownership판정없다.

노드당 후보 최대 LEX8/ABS20/REL32, 깊이5/잎32로 고정한다. 두단계 lookahead는 모든 해당노드사건의 전체 공동손실로 채택한다. R/root/노드밖분포고정이면 node손실차이는 전체손실차이다. depth cap의leaf에서는split없고최대63회의build방문이므로 split 평가 보수상한은 LEX8568/ABS51660/REL131040, 자연3arm합191268이다. 코드 공통하드상한131040/모델이고 실제 arm별상한도감사한다. 이공식은 선택된후보의split검사만이며 전체pool의 입력균형·partition 검사/마스크생성/코덱/통계/확률평가시간이빠졌다는뜻이아니다. 모든실행을WATCH로총회계하고 해당입력검사횟수/마스크row횟수/손실Credit trace도저장한다. 모든탐색의전역최적성은주장하지않는다.

같은 새학습기를 사전고정 POSITIVE/CONFLICT/NEGATIVE와 CONFLICT target반전에서 검사한다. finite6atom uniformR이며 자연부모아니다. CONFLICT에서 최선예약단일분기gain0/두단계채택 양성, relative가absolute보다양성, NEGATIVE무분기, FIT에서EXACT/필드와같은partition의relation예약4개가탈락하지않는alias검사를한다. 이는고정fixture의보존만이며모든상호작용보장이아니다. synthetic 실패면 자연fit으로넘어가지않는다. 원B109 fixture파일은읽기참조이며이전모델이나fit출력을이어받지않는다.

INNER_COMMON/완성된INNER_ARM각파일을즉시저장하고전체INNER_FIT_STATE/INNER_FREEZE를 INNER_VALID전에저장한다. 세arm/강한대조/최종MODEL/PARENT/freeze/DEV가완료되기전품질PASS없다. checkpoint는자동이어학습허가가아니다. trace는node mask/예약후보/두단계제안/단계별credit손실을저장한다. 최종재귀손실과당시lookahead를구분해감사한다.

main90초/audit30초/실패포함120초·CPU1thread·512MiB하드한도. synthetic전체검사/parent/3tree+exactcontrols/inner선택/fullA재집계/freeze/DEV/실제저장/감사가포함된다. 노출개발B를보고예약/깊이/tau/alpha/seed수리하지않는다. main이자원·횟수상한에걸리면재실행하지않는다. 전체128literal제한없고 tree self-containedcompact8MiB 이하, MODEL/PARENT/INNER prettyUTF8실제각64MiB 이하. 준비·compile·보고·review벽시계는별도이며전체LM비용이나속도우위와구분한다. GPU/teacher/외부모델/새corpus/CAL/TEST/HOLDOUT/B93EVAL/봉인해제0.

주관문은 REL이R/ROOT/SOURCE/CONTEXT/PAIR/ADDITIVE/LEX/ABS전체보다전체DEV손실개선1e-8bit초과, newsource/newpair에서ABS개선1e-8bit초과,13doc재표집2000회 seed11003에서매회최강대조를고른95%구간하한>0. 이미노출TRAIN개발신호만으로새문서문턱통과나단계②완료로올리지않는다. 원문전체행·기호·BPC·group/docgain·Credit·reservation·합성·innerpruning·exactcounts·freeze·정규화/종료·CI를독립Unicode감사한다. 모든split후보의목적함수최적성은인증하지않는다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%활성유지. 목표는 Transformer를같은조건에서실측초과하는전체알고리즘이며이번부품완성을목표달성으로대체하지않는다.

실행전 수치경계 고정: split 채택/후보갱신 최소차이와 INNER 가지치기 tie는1e-7bit다. 독립Credit는 before/after/gain차이1e-8이내와 raw gain>0을함께확인한다. 가지치기 raw gain이 tie문턱의2e-8이내면 수치경계판정으로별도집계하고 native결정을존중하되 유지된분기의raw gain>0을요구한다. 그밖은raw결정boolean과완전일치해야한다. 전체DEV품질관문1e-8bit/문서CI는바꾸지않는다. 이설정은child0/품질미관측에서고정했다.
