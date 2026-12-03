# B113 학습 문서 밖 변수 끝부분 후보 재사용 진단

전체 GOAL 계속 요청의 작은 CPU 단위다. 이전 턴은 B112 원시 결과의 판정·비용·불변 종결 및 방법 검토로 authoritative state를 변경한 progress다. 전체 목표는 일반 LM의 품질 또는 총비용 이점과 동일 조건 Transformer 비교이며 이번 진단으로 대체하지 않는다.

LM 장점은 단어 전체를 외우지 않고 다른 어간에 같은 출력 변환을 재사용하는 것이다. 경로는 canonical 가역주소 → 학습 자료의 변수/literal 변환 → 다른 어간·문서의 정답 후보 지원 → 문맥별 호출의 실제 전체 우도 → 독립 품질·총비용 → 통합·확대 → Transformer 비교다. 이번 검사는 후보 지원까지며 확률·문맥 호출 학습은 없다.

입력은 B71 TRAIN_ROWS.npz doc/y, B77 TRAIN_RECORDS.json doc/pos/w/d, glim_encoder.py와 B112 기록의 읽기 참조다. A13={0,9,13,24,28,32,38,49,53,69,80,84,88}만 실제 통계에 쓴다. 물리적 원문 파일은 A/B를 포함하지만 A만 파싱한다. A전체4718사건/20694기호. sorted(A)의 짝수 인덱스 F0={0,13,28,38,53,80,88}, F1={9,24,32,49,69,84}. F0→F1과 F1→F0을 양방향으로 실행한다. 양방향을 두 독립 연구로 세지 않는다. 현재 자료와 B112 문법이 이전 연구에 노출됐으므로 미노출 최종시험이 아니다.

B112 동일 문법·지원·순위·상한이다. source/target 순한글, 길이<=32, 실제 과거8chunk, old/new 끝부분 각<=4, nonempty variable prefix의 가능한 모든 경계. 고유(doc,pos)2개·문서2개·variableprefix2개 지지. 길이차 또는 최대 끝부분span>=2 후보만 선택한다. 지원수내림차순/old,new Unicode 사전순, 최대64개. 원시20000규칙/200000witness/방향 초과면 중단하고 재시작·증액하지 않는다. 두 방향의 RAW_LEDGER와 MODEL을 모두 freeze한 뒤 검사측 후보를 실행한다. 전체A에서 만든 B112의11규칙/지원/어간을 두 방향 모델에 재사용하지 않는다.

State는 방향별 canonical old/new span과 학습 문서·규칙별 변수 부분·지지 장부다. Write/Credit은 해당 학습 문서의 프로그램 발견·지원/순위 선택이다. Compose는 현재 source의 변수 prefix + 학습 literal newtail이다. Read 후보 API는 학습 model과 실제 과거 history만 받는다. 정답·target 길이·target 한글 여부는 후보 생성에 쓰지 않는다. 과거 empty/nonHan chunk는 거리에서 보존하고 실행 재료에만 기권한다. 각 행 최대8*64=512action, 같은 출력의 여러 호출과 distinct output을 구분한다. COPY는 실제 과거8chunk의 전체 원문 단어와 대조하므로 다른 source를 복사하는 정답도 비복사 기회에서 제외한다.

LegalOutput은 합법 한글 어절의 유한 후보만 검사한다. 실제 경계·비한글·빈chunk·EOS를 행/기호 분모에서 빼지 않고 metadata로 보존하지만 생성 경계확률·전체 공동분포·BPC는 이번에 없다. boundary를 맞힌 것으로 주장하지 않는다. 후보에 정답 word가 있는지는 관측 후의 분석이다. natural_next_word_coverage와 program_no_copy_hit를 분리하고 미등록 target word/미등록 joint atom/source word/규칙별 unseen variableprefix를 각각 기록한다. 마지막 두 항목은 정답과 일치하는 호출에 대해 기록하며 예측기의 사전 조건으로 쓰지 않는다. 반대 검사문서의 단어를 프로그램 발견·지원·순위·stem novelty 기준에 쓰지 않는다.

모든 행의 실제 과거·COPY hit·action 원문 출력·rule/distance/sourcepos·중복·정답 hit·미등록 그룹을 저장한다. negative/non_target output은 실제 관측 word와 다르다는 의미이며 모든 대안이 언어학적으로 부적절하다는 판정은 아니다. 유효 후보 행과 정답 후보 행의 차이를 호출기의 정밀도나 실제 잘못된 호출 횟수로 오해하지 않는다. 아직 호출 정책이 없으므로 실제 실행 결정·학습 품질은 없다.

가설은 학습 문서 밖에서 프로그램이 COPY로 지원되지 않는 정답 word를 하나 이상 지원한다는 최소 필요조건이다. 양방향 합계>0이면 LIMITED_SIGNAL_CROSSDOC_WORD_OPPORTUNITY,0이면 NO_NONCOPY_WORD_OPPORTUNITY_IN_SCOPE. 이 최소조건은 유용한 규모·성능 채택문턱이 아니다. 새로운 target word/source word/규칙별 변수 부분의 기회를 별도로 기록한다. 작더라도 성공 단어만 골라 문턱·범위를 바꾸지 않는다. 현재 후보들의 미래 우도 이득 상한이나 전체 글림의 가능성을 이번 count로 선언하지 않는다. oracle/부모R/호출학습은 이번에 실행하지 않는다.

별도 Unicode 감사는 native discover/Read를 호출하지 않고 원문에서 모든 경계·지원·순위·두 방향 학습 문서의 raw bank와 검사 candidate를 재생성한다. 모든 row/action·distinct output·COPY·hit·novelty·doc/result counter를 대조한다. native Read API에 target가 없다는 구조와 고정 과거 입력의 불변·codec11172·모델/장부 freeze도 검사한다. 이것은 동일 작성자의 별도 구현이며 독립 에이전트 검토와 구분한다.

CPU1thread·256MiB, MAIN20초+AUDIT10초=누적30초, 실제 UTF8 pretty JSON 각32MiB. WATCH는 실패 포함 모든 child 비용을 보존한다. 자원 상한 도달 시 재시작/증액/다른 child 우회 없음. 사전 compile·검토·보고 벽시계는 별도이며 전체 LM 효율 우위로 읽지 않는다. 신규 corpus/GPU/유료/teacher/외부모델/CAL/TEST/HOLDOUT/B93EVAL/봉인해제0. B112 source/결과/LOCK는 변경하지 않는다.

단일 기존 레드팀 /root/glim_stage2_redteam_replacement 를 재사용해 설계·결과 검토를 요청한다. 이번 실제 검토 범위를 REVIEW_STATUS에 기록한다. 사용자와 전체GOAL 계속 요청 범위의 진단이며 레드팀 의견을 완료된 품질 검증으로 대체하지 않는다.

실행 전 레드팀 검토 반영: MODEL/장부를 먼저 동결한 뒤 target 없는 CANDIDATE_ROWS를 별도 저장·hash하고, 그 뒤 정답과 대조한다. 다음 호출기 파일럿의 자원 배분 준비 기준은 비복사 정답후보20고유사건/5문서 및 그중 규칙별 새 변수접두부5사건/3문서다. B96의 작은 지원 기준을 참고한 운영상 최소치이며 성능이나 통계적 검정의 충분조건이 아니다. 미달이면 현재 bank에 더 복잡한 호출기를 즉시 붙이지 않고 원문 관계의 후보 범위 또는 증거 공유 단위를 검토한다. 이 기준은 결과 관측 전에 고정한다.

①100%(4/4),②83%(5/6),③~⑥0%대기·최종0%·전체GOAL활성. 이번에는 순차 단계나 최종 목표 달성으로 올리지 않는다.

실행 전 집계 문구 명확화: 새 변수접두부는 각 규칙의 학습 witness 집합과 비교해 판정하고, 준비기준5사건/3문서는 여러 규칙·양방향에서 겹치지 않는 고유 검사행을 합산한 값이다. 한 규칙 각각에5사건/3문서를 요구하는 기준이 아니다. 구현과 최소치 수치의 변경은 없다. 원래 계약/LOCK를 PRE_CLARIFICATION 파일로 보존했다.
