# B136: 동결 CONF 이득의 잎·출력·문서 분해

2026-10-07. 활성 GLIM_DEFAULT_GOAL의 작은 CPU 진단이다. 직전 B135는 공동 출력 선택의 원시 CONF +12.770109157비트와 실제 배포 NO_GAIN을 실행·독립 검산으로 확인한 progress다. B135 LOCK/CLOSURE/코드/판정은 보존한다.

## 목적·LM 역할·계보

목적은 +12.77비트가 어떤 고정 입력 잎·출력 부분·문서에서 생겼는지 확인하는 것이다. canonical 어절 조건 → 고정 잎 → C/V/T 조건부 count → 합법 Q의 행별 증거를 분해한다. 반복되는 후속 분포의 공유 단위를 다음에 정하기 위한 원인 구분이며 새 LM이나 새 조건 발견이 아니다.

B135의 공동 조건/field, B134 ROOT, B114/CFOR 조건부 출력, B129 공유 손실 분해와 B130 평균/표본수 혼재 진단이 가까운 선행이다. B135는 마지막 어절의 VALUE/HAN/EXACT만 골랐고 RELATION0개였다. B129는 종성 공유집합의 배포 손실, 이번은 미채택 동결 역할 트리의 CONF 이득을 분해한다. 같은 후보의 seed·벌점·지원·트리·field를 수정하거나 다시 채택하지 않는다. 봉인된 suffix/cache 계열 재실행과 C5X 확대0이다.

## 입력·고정·자원

B71 원문 A13 중 PROP6 10,668기호,CONF7 10,026기호,총20,694기호만 사용한다. 적격 역할 위치는 PROP2040/CONF1999이며 실제 원문 재구성으로 검증한다. B13 상태·개발 점수·보호 평가·B116·새 corpus·GPU·외부 모델·teacher·유료0이다.

B128의 R PROP문서제외/CONF prior, B135의 고정5제안과 ROOT_SELECT를 쓴다. 기존 PROP 빈도를 고정 구조에 다시 집계해 원시 CONF 계산을 재구성한다. 새 부모fit·조건검색·field선택·채택·A전체배포 재학습은0이다. 고정 구조의 PROP 충분통계 재구성6개는 비용에 명시한다. 생산에서 새로 R 부모를 fit하지 않는다. 감사는 동결 PROP 부모를 원문에서1개 재구성해 CONF prior를 대조한다.

CPU1thread main30초/audit30초/실패 포함총60초,256MiB,산출물64MiB다. main/audit 각1회가 기본이며 일반 구현 오류만 원본을 보존하고 남은 단계·총예산에서 수리할 수 있다. 한도 중단 뒤 재실행0이다. 자연 조건 검색·합성 학습0이다. 준비·보고·레드팀 벽시계·전력·단일 배포 전체 비용은 미측정이다.

## 고정 분해와 대조

7열은 BASE,ROOT_SELECT_RAW,C_ONLY_TRUE,JOINT_REL_TRUE,JOINT_ABS_TRUE,JOINT_REL_SHUFFLE,JOINT_REL_JAMO다. BASE는 B135의 word-start 공통 C/pooled V/T이며 전체 CONF 비적격 부분은 변하지 않는다. 같은 적격1999행에 대해 확률·branch·field·PROP prefix count N/target count n·p0/pF·혼합 무게를 저장한다. B135의 원시 CONF 총합·문서합·잎 지원·반복 노출 불변과 맞아야 한다.

Q0=(R+S)/2,S=R_H*p0C*p0V*p0T,선택 field의 t=pF/p0F,w=S/(R+S)다. 한 field만 바뀌므로 정확 gain은 log2(1+w*(t−1))이다. t=1은0이며 pF=(n+64*p0F)/(N+64)다. count0은 BASE다. 이 식은 혼합 감쇠를 분해하며 독립적인 새 학습 원리나 인과 효과 추정이 아니다.

행별 gain을 고정 잎·문서·선택 field·출력 C·선택 field의 출력값·조건부 prefix·출력 glyph별로 각각 합산한다. BASE 대비12.770109비트와 원시 ROOT_SELECT 대비44.659838비트를 각각 재구성한다. 각 분할의 합계는 원래 총합과1e-8비트 안에서 같아야 한다. 분할끼리 겹치므로 여러 표의 이득을 더하지 않는다. 고정 prefix 지원 구간은0/1~15/16~63/64~255/256이상이며 NONE은 별도−1이다. N은 PROP의 실제 예측 분모 지원이지 CONF 관측수가 아니다. 수치 동률과 재생 비교는 B135 원래 허용오차1e-7비트·확률log2 1e-12를 유지한다.

JOINT의 V세 잎/C한 잎의 합,기록된 희귀 `수` 잎의 합,문서별 잎 합을 보고한다. 양/음/중립 행수는1e-12비트 수치 중립 구간으로 분류하며 원시 signed 합과 양/음 비트 합은 그대로 보존한다. 이 구간은 품질·채택 문턱이 아니다. 그룹을 제외한 합은 같은 저장행의 산술 잔여이며 새 fallback 모델이나 해당 그룹 삭제의 품질이 아니다. group 순위는 진단용이며 최상위 그룹을 새 제안·채택·문턱에 쓰지 않는다. 고정 C_ONLY·ROOT_SELECT_RAW·ABS·SHUFFLE·독립 JAMO가 대조다. 실제 RELATION 사용과 last-word unary 조건을 구분한다.

## 독립 감사·판정

감사는 신규 생산 core/run을 import하지 않는다. B135의 동결 Unicode reference에서 필요한 원문/부모/조건/통계 함수만 복사하고 기존 local parts/y/cv를 사용한다. 새 조건 검색 함수는 호출하지 않는다. 원문21천기호에서 PROP/CONF 상태,고정 잎,PROP count,BASE,원시6확률·혼합 항·전체 분할표를 독립 재구성한다. 원시 CONF와 B135 합/문서/지원 일치,TRUE/JAMO·REL/ABS 동치,0count/빈 prefix 처리와 입력 조건의 목표 불변을 확인한다.

행별 부품과 혼합식의 최대오차·집계 합계·원본hash를 검산하면 PASS_FROZEN_CONF_DECOMPOSITION이다. 신호 원인을 저장행의 어느 집단에 귀속시킬 수는 있지만 새 분포에서의 인과·일반화·native 고유 품질·비트 속도·전체 LM 비용·Transformer 성과는 판정하지 않는다. B135의 채택/배포 판정은 그대로 유지한다.

같은 승인된 연속 읽기 전용 레드팀을 재사용한다. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%,GOAL 활성이다. 이 진단을 관계 알고리즘 완성으로 세지 않는다. 결과 뒤에 후속 가설을 정하며 자동 후속 실행 예약0이다.
