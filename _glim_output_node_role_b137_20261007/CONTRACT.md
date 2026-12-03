# B137 출력 부분주소별 어절 조건 학습

2026-10-07. 활성 GLIM_DEFAULT_GOAL의 작은 CPU 진단이다. B136 실행·독립 감사·폐쇄는 progress다. 원본과 봉인은 유지한다.

2026-10-08 실행 전 운영 반영: 개정 GOAL을 이번 LOCK에 포함하고,과거 LOCK의 GOAL 한 참조만 보존 원본의 정확한 해시로 대조한다. 과거 코드·LOCK·결과·판정은 수정하지 않는다. 독립 감사는 각 학습단위의 탐색수를 직접 합산해 RESULT 총계와 대조한다. 이전 GOAL 생성은 실행 상태 변경이며 연구 성과로 세지 않는다.

이번 묶음의 남은 관문은 관계 발견 → 동결 예측 개선 → 새 단어군·문서 재현이다. B137은 그중 출력 부분별 문맥 공유의 예측 개선을 판별한다. 등록 양성이면 후보를 동결해 출처·노출·승인 범위를 확인한 새 단어군·문서 검증으로 연결한다. 무이득이면 이 조건은행·깊이·V 출력 forest 경로는 종료하고 관계의 학습 상태·공유 단위를 다시 설계한다. CONF 출력별 사후 수리나 문턱 조정으로 이어가지 않는다. 구현 오류·한도 중단은 자연 무이득으로 바꾸지 않고 증거 부족으로 기록한다. 이 진단은 단계②의 완료 증거가 아니다.

LM 역할은 입력 완료어절의 canonical 주소와 후속 출력 C 부분주소를 함께 공유 단위로 정해,한 공통 입력 트리의 서로 다른 후속 분포 평균을 줄이는 것이다. 단계②의 실제 count/조건 발견을 검사하며 통합 LM·Transformer 목표를 이 후보로 축소하지 않는다. B136 출력별 상충은 새 가설의 관측 단서이고 출력별 트리가 반드시 개선된다는 증명은 아니다.

가장 가까운 선행은 GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL이다. 그 forest는 출력 문법노드별 raw lag256/Gini/이진 calibration count를 썼고 SCALE_1M은 PASS였다. TRUE estimated char6.846205128과 sampled choice gain .03491682007은 보존한다. 전체 원문/단일배포 Transformer 결과가 아니다. 이번은 raw lag 대신 완료어절 canonical 조건,이진 대신21항 V분포,학습 impurity 대신 R가 섞인 전체 Q의 문서제외 로그손실을 쓴다. per-output forest 자체는 새 발명이 아니다. 기존 C5X 폭·깊이·window 확대나 봉인 재실행0이다.

B135는 모든 출력에 하나의 역할 tree와 leaf field를 적용했다. 이번은 출력 C별 독립 입력 partition을 배우며 조건bank/깊이2/노드32후보/min PROP분기16/tau64는 유지한다. 같은 NONE/V 공통 트리 WHOLE_V를 새로 학습해 그 제약을 직접 대조한다. B115는 현재 입력prefix 지원으로 고정 R/S 혼합량을 바꾼 방법이고,CFOR/B114는 고정 입력조건의 count/출력이다. B132는 입력종성×출력C부분의 비율 pooling이다. 이번의 input word/output C별 partition 발견과 구분한다.

State는 PROP문서별 C-prefix별 조건 잎의21정수 V count,조건bank와 트리,기존 R/BASE다. Write는 관측된 과거 두 완료어절의 조건과 실제 후속C/V에서 count를 기록한다. Compose는 동일 prefix/leaf의 문서 count합이다. 학습된 tree끼리 임의 합성은 주장하지 않는다. Read는 각 합법 후보 글자의 C주소에 해당하는 트리를 조회하고 과거 완료어절만으로 leaf를 고른다. 출력 C는 확률함수의 출력 좌표이며 정답으로 inputselector를 고르지 않는다. 모든C/V후보에서도 같은C의 입력 branch는 같아야 한다.

BASE는 B134 ROOT의 word-start C/pooled V/T다. C와T 및 Han총질량을 고정하고 V만 변경한다. leaf NONE/N0는 정확BASE다. V21항은 (n_v+64*p0_v)/(N+64),Q=.5R+.5R_H*p_C*p_V*p_T다. 한 입력조건이 모든 출력에 필요한지와,출력부분별 서로 다른조건을 쓸 수 있는지를 비교한다.

입력은 B71 A13만: PROP6[0,9,13,24,28,32]10668기호/적격2040,CONF7[38,49,53,69,80,84,88]10026기호/적격1999,합20694기호다. B13 상태·점수·B116·보호평가·새 corpus·GPU·teacher·외부 model·유료0이다. 생산 신규R부모fit0,감사PROP부모1개를 원문 재구성한다. PROP 제외 prior/pooled/ROOT는B128을 그대로 쓴다.

모든 조건bank는 전체PROP의 과거 어절만으로 각kind마다 먼저 만든다. output별 literal순위로bank를 다시 만들지 않는다. REL_TRUE/ABS_TRUE/REL_SHUFFLE/REL_JAMO 각19prefix,공통WHOLE_V TRUE1개,총77이하 자연 학습단위다. 빈PROP prefix는 학습 없이NONE다. 각단위 depth2/32후보,split2080/field loss16644 이하이며 총160160 split/1281588 field loss가 상한이다. NONE/V만 선택한다. TRUE와JAMO는 독립 조건/fit/count가 같아야 한다. SHUFFLE은 입력glyphperm을 사용하고 출력좌표는 동일하다. kind간 관측지원 차이는 보고한다.

공통WHOLE_V도 같은전체PROP bank/목적함수/깊이/leaf선택이다. 추가 BASE,기존GLOBAL_V,동결B135 rawJOINT,PROP exact SOURCE_FULL을 강한 대조로 쓴다. SOURCE_FULL은 고정정확어절 count 재구성1개이며 조건검색은 아니다. 새forest의19개트리로 탐색·저장량은 늘어난다. WHOLE 대비 한 점 이득만으로 동일비용의 독립 인과·native 고유성을 주장하지 않는다.

PROP에서 전체forest를 동결·저장/reload한 뒤 CONF에서 prefix별 수정·채택·NONE 재조립 없이 한모델로 단회 점수한다. 전체10026 원문기호를 평가하며 비적격·비한글·경계/EOS는 모든 새모델에서BASE와 정확히 같다. primary PREFIX_REL_TRUE,quality 대조 BASE/GLOBAL_V/FROZEN_JOINT/SOURCE_FULL/WHOLE_V,각 .002BPC 개선과 문서bootstrap2000/seed13701의최강대조95%bit이득하한>0을등록한다. 실제 조건분할이 있어야 관계조건 학습의 제한적 양성이다. 추가CONF학습·벌점/지원 수리·사후prefix필터·A재학습·B배포0이다. 이 관문은 이번 새로운PROP동결forest 진단이며 B135 원래 채택 기준과 거절판정을 바꾸지 않는다. 기존 노출 A범위의 LIMITED_SIGNAL 또는 NO_GAIN이며 독립최종 일반화는 아니다.

감사는 신규core/run을import하지 않는다. Unicode 조건bank,문서별Counter/scalarQ로 모든기록leafloss/후보/선택/동결count·공통tree·CONF확률/원문전체점수/관문을재구성한다. 두실제CONF 입력어절과균등양수기본분포에서11172출력×5학습모델의기계적질량·양수지원·C질량·targetblind·빈count/prefix복귀를양쪽검사한다. 이는 자연Rdense 확률의전수평가가아니다. 모든legal C/V주소와동일context라우팅을대조한다.

CPU1thread,main30초/audit30초,실패포함총60초,256MiB,산출물64MiB,각1회가기본이다. cap뒤재실행0. 일반오류만원본·비용보존후남은예산수리. 준비/보고/레드팀벽시계·전력·전체LM배포비용은미측정이다. 연속읽기전용레드팀을재사용한다. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%·GOAL활성이다.
