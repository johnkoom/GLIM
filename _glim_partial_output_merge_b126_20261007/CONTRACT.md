# B126 한 출력 단계의 관계 장부 집합 학습

2026-10-07, 실행 전 작은 CPU 자연 예측 진단. 활성 기본 GOAL 유지. 이전 B125는 완료된 진척: 자동 집합 생성·자연 채택 실패·독립 검산이라는 새 근거를 남겼다. 이번 질문은 입력 종성 집합이 다음 글자 **전체 법칙**을 공유해야 했던 B125의 제약을 완화해, C 또는 V|C 또는 T|CV 한 단계만 공유 집합을 학습할 수 있는가다. 이는 확정 실패 원인이 아니라 새 가설이다.

LM 경로: native 문자 부분주소 → 학습된 출력 단계별 관계 장부 집합 → 일부 법칙만 공유하면서 나머지 법칙 보존 → 전체 합법 예측·저장/조회 비용 → 향후 통합 일반 예측·Transformer 동일예산 비교. 이번은 첫 두 연결의 자연 진단이다.

## 선행과 실제 변경

CFOR·B114도 조건부 출력 count를 사용했다. B105~B107은 제공된 연산과 필드관계 상태의 점수 공유를 학습했고, B117은 동결 R/S 전문가의 노드별 신뢰를 바꿨다. B125는 학습된 입력집합마다 전체 다음 glyph law를 같이 사용했다. 이번은 source 집합을 **한 조건부 출력 단계의 관측 count 공유 범위**로 직접 만들고, 다른 두 단계는 pooled count로 유지한다. chain·필드 공유·문서 제외·탐욕 merge의 첫 발명이나 전체 과거 비중복을 주장하지 않는다. B125/B124 재개·seed/벌점/K 수리, 사후 ㅎ 집합 주입, 봉인 연산 재실행이 아니다.

## 입력·부모·출력

PROP6/10668, CONF7/10026, A13/20694, 반복 노출 개발 B13/24040 기존 원문기호만. B125와 같은 동결 PROP·A 부모, 새 부모fit0. branch와 pooled count만 문서 제외하며 부모 R와 PROP source alphabet은 전체 PROP 기반. 완전 OOF·독립 최종 평가 아님. 새corpus·보호자료·GPU·teacher·유료0.

source 활성은 과거 두 한글이 있는 한글 출력 사건이며 읽는 것은 최근 한글의 종성이다. TRUE는 native58의23비트 종성 부분주소 마스크→합법28주소표, JAMO는 raw Unicode ordinal, SHUFFLE은 기존11901 치환 후 같은 부분주소다. 출력의 C/V/T 인덱스는 native code의 가역 필드 분해를 사용한다. 주소 인덱스는 정확 count 위치이며 의미 embedding이 아니다. 문맥 word는 보존한다.

모델은 한 field f∈{C,V,T}와 source membership 집합들을 갖는다. 공통 전체 glyph count에서 세 조건부 확률 pC,pV,pT를 만들고 f만 집합별 충분통계로 교체한다. C는19count, V는19×21count, T는19×21×28count를 사용한다. 동일 tau64·부모의 조건부 prior를 유지한다. Q=.5R+.5Hanmass×pC×pV×pT. 각 단계 정규화로 합법 공동분포와 한글 질량을 보존한다. 실제 다음 글자 필드를 확률 함수의 조건부 prefix로 쓰는 것이며 정답을 먼저 주는 경로 선택이 아니다. source 그룹과 선택 field는 예측 전에 동결한다.

미관측 PROP source는 해당 단계 pooled fallback. 문서 제외 뒤 그룹의 해당 prefix count0이면 부모의 그 조건부 prior로 복귀한다. 배포 A에서 그룹 전체 count0이면 pooled 해당 단계로 복귀한다. 합법 source0·과거 한글 없음−1·미관측 source·prefix count0을 구분한다. A 재집계에서 MERGE 집합 범위를 늘리지 않는다. 비한글·EOS·과거 두 한글이 없는 비활성 사건은 부모 R 확률을 그대로 쓴다.

## Credit·탐색·CONF

source 종류3×field3을 독립 학습한다. PROP 관측 종성 각각으로 시작하고 B125의 scalar cache 탐욕 합치기를 사용한다. **합친 field 확률만 교체한 최종 Q의 로그 이득**을 계산한다. 다른2field의 pooled 문서 제외 확률·R·tau는 고정한다. 부분 head logloss를 최종 Q gain으로 대체하지 않는다. 같은 field의 다른 source 집합은 사건을 공유하지 않으므로 영향 없는 pair gain을 재사용한다. 점수 소수7자리>0인 최고 pair, 동률 작은 maskpair. source/field별 최대729pair·27merge, 전체6561pair. 전역 최적 분할 아님.

source별 세 field의 전체 PROP 경로 분할과 NONE을 공통 CONF bank로 둔다. 설명 벌점은 B125의 fallback 포함 K_eff Stirling 회계에 **field 선택2비트**를 더하고, source별 공통 bank 수 log2(N+1)을 더한다. 휴리스틱·실제byte/유의성 증명 아님. 학습 그룹 PROP·CONF 지원16 이상, gain>벌점,7문서 중4문서 양수일 때 최고gain−벌점/소수7자리/field순C,V,T·partition순으로 채택한다. NONE은 세 단계 모두pooled. CONF에서 그룹 생성·강제 합치기 없음. 거절 이유를 support/gain/document별로 남긴다.

TRUE/JAMO의 raw source와 canonical ordinal 동률이 같으면 같은 count·분할·확률이 기대된다. 자모는 사후 집합을 제공받지 않는다. 이는 native 전용품질 검증이 아니라 동정보 관계 학습 대조다. SHUFFLE source 점유는 다를 수 있다.

각 source의 SEPARATE_C/V/T 대조는28종성별 해당 단계 count를 쓴다. MERGE는 CONF가 선택한 field/집합이다. SEPARATE의 초기 분리 효과와 실제merge 추가gain을 각각 보고한다. 모든12모델 A 재집계·저장·기능reload·MODEL_FREEZE 뒤 B 상태/예측을 만든다. 고정 R/FIXED/SUPPORT/SHARED/B119_JAMO/B124_GROW_TRUE/B125_SEPARATE_FULL과 새 SEPARATE9/MERGE3을 비교한다.

주 모델 MERGE_TRUE가 동치 MERGE_JAMO를 제외한 모든 대조보다 .002BPC 이상 좋고 문서bootstrap2000회 seed12601의 최강 이득95%하한>0이면 LIMITED_PARTIAL_OUTPUT_GROUP_GAIN, 아니면 NO_GAIN_IN_PARTIAL_OUTPUT_MERGE_SCOPE. 노출 개발의 원문전체 점수이며 독립최종/고유표현/TF성과 아님. 개발 결과로 다른 field·경로·문턱을 다시 선택하지 않는다.

## State·Write·Compose·Read·자원·감사

State=field와native종성집합·해당stage count·공통glyph count. Write=source 부분주소·target 가역필드 통계의 정수count. Compose=고정집합의 count합 및 배타적source집합 합치기. 서로 다르게 학습한 분할 간 정확합성은 보장 안 함. Read=native부분주소→학습집합→해당stage 충분통계+다른stage pooled. Credit=정확 최종Q merge gain+CONF채택. LegalOutput=위조건부정규화+양수R. lookup·부모장부·codec 비용을 숨기지 않는다.

CPU thread1 main30초/audit30초/실패포함 누적60초,256MiB,64MiB. 모든field학습·준비·save/reload·개발예측은 main WATCH 포함. 잠금 뒤 각1회, 한도초과 재개·노브 수리 없음. 옛 strong예측·독립감사·closure 재사용 범위를 명시한다.

독립 audit는 신규core를 import하지 않고 Unicode/Counter·np.unique·다른문서 직접합으로 모든merge·CONF·새확률·합법dense질량·stagecount·주소binary·shard합·targetblind·TRUE/JAMO를 확인한다. 각field 안정2집합, source와무관한pooled, 활성0 합성 대조. 부모미제외·반복개발·field/shared/output변경 묶음의 단독인과 미확인은 보존한다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성. 부품 양성·검산·번호를 전체 목표 완성으로 바꾸지 않는다.
