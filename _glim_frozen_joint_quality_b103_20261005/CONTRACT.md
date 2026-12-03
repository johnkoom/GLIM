# B103 후보 — 동결 공동관계 선택기의 품질 검사

상태: 실행 전 계약. B103 코드 준비·실행/점수0. B102는 전5모델의 원래 rawgradient≤.001 및 전체 FIT독립검산을 통과했다. main30.030517초 TIME_LIMIT/전체40.905691초 비용은 보존한다. B102 cap/main 재개 또는 재학습이 아니다.

LM 장점: 과거 source/donor/제3 문맥의 초중종 공동관계를 여러 어절에서 공유하는 선택기가 같은 원문의 예측 손실을 낮추는가. 단계② 관계 선택의 자연 품질 질문이며 모양의 의미 자동 생성/전 과정 이진 연산/전체 비용 우위를 가정하지 않는다.

고정 입력: 불변 B102 MODEL.json/동결 모델hash/독립 FIT감사, B100 causal feature와 kernel, B96 BANK 및 FIT/DIAG, B99 GLOBAL/FIXED/COPY/R 비교. 동일 exposed TRAIN DIAG13문서/5664행/24040기호. 모델/초기/seed/λ/조건/문법/후보/gate/COPY/부모/계수는 변경하지 않는다. 새 optimizer 호출/모델 선택/warmstart0. B102의 저장되지 않은 품질 값은 입력으로 사용하지 않으며 최종 품질은 처음 완결 산출한다. 기존 개발 DIAG이므로 독립 시험이라고 하지 않는다.

B103 전용 코드의 objective/projection/intervention은 B102 AST와 동치 확인한다. B102 모델을 읽어 전용 경로에 같은 값으로 저장하고 입력hash를 고정한다. 조상 writer나 report를 호출해 불변 B102 폴더에 쓰지 않는다. 검산된 grouped 코드로 TRUE와SHUFFLE DIAG 질량을 순차 구축하고 모든 동결5모델 및 SELECT_ONLY/MASS_ONLY 점수를 저장한다. 같은 전체 원문 글자·경계·비한글·미등록·EOS 분모를 유지한다.

품질 관문은 B100~B102와 같다. JOINT가 PAIR_ONLY/ADDITIVE/JOINT_SHUFFLE/CONTEXT_GATE_ONLY/GLOBAL/FIXED/COPY_ONLY/R/MASS_ONLY 각각 대비 총손실≥1bit·문서bootstrap1000/seed10001 95%하한>0, 생성지원≥20행/5문서. SELECT_ONLY−GLOBAL≥1bit·문서하한>0 및 생성 비복사층 SELECT_ONLY−GLOBAL≥1bit·JOINT−MASS_ONLY≥1bit도 필요하다. 전층/복사가능GEN/비복사생성/미등록어/문서별차이를 전부 기록한다. 관문을 결과 후 변경하거나 승자 모델을 새primary로 고르지 않는다.

독립 검산은 같은 동결계수의 DIAG 전행을 별도 dense식으로 재계산한다. SELECT/MASS는 후보별 valid/invalid 집합 질량을 직접 바꿔 합법 확률·COPY/NONE 불변을 확인한다. 모든 저장 lp/metric/층별차이/문서CI/관문을 별도 fsum과 고정bootstrap로 replay한다. FIT학습 검산은 B102 immutablehash로 계승하고 다시 fit하지 않는다. 같은정보 자모와canonical 고유비용/새문서 일반화/Transformer 성능은 후속별도 검증이다.

새 bounded 묶음: child 총40초/512MiB/thread1, main20+audit20. hash·입력준비·컴파일·예측·파일·감사 및 실패를 포함한다. 결과후 cap/계수/자료 증가0. cap 도달하면 결과와 부분 산출물을 보존하고 해당 실행을 재시작하지 않는다. 기존 B102 및 필요한 부모 계보 비용은 함께 보고하며 새40초만 전체 학습 비용으로 쓰지 않는다. 실행 전 코드/계약/input lock 및 위 관문을 고정한다. 기존 레드팀의 실제 결과 검토를 따른다.

새corpus/EVAL/보호CAL/TEST/HOLDOUT/GPU/외부모델/teacher/유료/봉인해제0. B93 EVAL 재선택·재학습·재평가 금지 유지. ①100%,②83%(5/6),③~⑥0%대기·목표0%·goal활성. 성공도 노출 개발 자료의 공동 조립 선택 증분까지만 주장한다.


실행 경로 고정: B103 전용 main은 MODEL byte동치 저장→고정인증 확인→DIAG TRUE/SHUFFLE compile→전5모델·2개입 예측→9대조/층별/문서CI/사전관문을 수행한다. optimizer/fit 함수는 호출하지 않는다. audit의 independent 함수 AST는 B102 독립 dense식과 동일하며, 새 FIT 검산 없이 B102 closure/모델/독립인증을 hash로 계승한다. watchdog은 모든 감사 수리파일 누적·종료 후 peak/time 판정도 유지한다. B102 비용 및 그 main 시간 초과를 지우지 않는다.
