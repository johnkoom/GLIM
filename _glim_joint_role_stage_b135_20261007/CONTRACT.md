# B135: 어절 역할 조건과 공유 출력 단계의 공동 학습

2026-10-07. 활성 GLIM_DEFAULT_GOAL 안의 작은 CPU 개발 진단이다. B134는 ROOT의 제한적 개발 양성과 관계 분할의 CONF 실패를 실행·독립 검산으로 확인한 progress다. 원본 코드·LOCK·WATCH·CLOSURE·판정은 보존한다.

## 목적·LM 역할·계보

목적은 이전 두 어절의 어떤 조건이 다음 글자의 어느 부분을 바꾸는지를 같은 예측 손실로 배우는 것이다. canonical 역할 주소 → 입력 조건과 출력 C/V/T 선택의 공동 Credit → 다른 문서에서 공유법칙 채택 → 합법 출력·전체 원문 → 독립 문서·총비용 → 통합·Transformer 비교 순서다. 이번은 단계② 부품의 개발 진단이며 장거리 의미관계 완성은 아니다.

B111의 역할 조건·깊이2 예약 탐색, B114/CFOR의 합법 조건부 출력, B126의 일부 출력 count 공유, B134의 두 어절 역할 입력을 재사용한다. B134는 C만 바꾸었고 B126은 최근 한글 종성 source에 대해 field별 merge를 했다. 이번은 같은 두 어절 조건에서 각 잎이 공유할 출력 단계를 함께 선택한다. 새로운 chain·Bayesian 수학·트리의 최초 발명으로 부르지 않는다. C5X 창·폭·깊이 확대·LCC fallback 및 HCTW/DCL V2/ELCC·봉인된 suffix/cache/AREM/BCTM 수리는 반복하지 않는다.

## 입력과 예산

동결 B71 A13 20,694기호·반복 노출 B13 24,040기호, 총44,734기호다. PROP6={0,9,13,24,28,32}, CONF7={38,49,53,69,80,84,88}. 생산 부모는 B128 문서 제외6개·B119 PROP·B114 A13을 재사용하며 새 자연 부모 fit0이다. B116·새 corpus·보호 평가·GPU·외부 모델·teacher·유료0이다. 조건 제안은 PROP, 채택은 CONF, B13은 개발이다. 전체 OOF·독립 최종 평가가 아니다.

CPU1thread main30초/audit30초/실패 포함60초,256MiB,산출물64MiB다. 자연 조건 fit5개, 깊이2·잎4·노드32·양쪽 PROP 지원16이다. 자연 split 평가10,400회, 잎×출력 손실 평가83,220회, 합성 split8,320회·잎×출력 손실66,576회가 각각 상한이다. 학습·표 준비·저장/reload·개발 예측·감사와 오류 비용을 WATCH에 포함한다. 한도 중단 뒤 재실행0이다. 일반 구현 오류만 원본을 남기고 남은 단계·총예산에서 수리할 수 있다. 준비·보고·레드팀 벽시계·전력·단일 배포 전체 비용은 미측정이다.

## State/Write/Read/LegalOutput

B134와 같은 두 한글 활성 Han 위치 중 현재 접두부가 비어 있고 직전 두 완성 어절이 비어 있지 않은 위치만 새 장부를 읽는다. 나머지는 동결 SEPARATE_C다. 현재 두 어절과 입력 조건은 목표 관측 전 상태에서 읽는다. 후보의 C/CV는 조건부 출력 계산에만 쓰며 입력 잎·field 선택에는 쓰지 않는다.

한글은 canonical58, 비한글은 U 태그/codepoint로 주소를 보존한다. TRUE는 실제21/14/23비트 필드를 읽고, SHUFFLE은 B119 동결 순열 뒤 같은 조건을 쓴다. JAMO는 별도15비트 주소·독립 학습이다. 조건행렬은 transient Boolean 값이며 학습된 embedding이 아니다.

적격 어절 시작의 공통 C와 전체 활성 glyph의 pooled V|C,T|CV를 BASE의 조건부 분포 p0로 쓴다. C는 word-start count와64 R_C/R_H, V/T는 B134와 같은 pooled count·64 R 조건 prior다. Q0=(R_y+R_H p0C p0V p0T)/2다. A 재집계 BASE는 동결 B134 ROOT와 최대 log2 오차1e-12 안에서 같아야 한다. 비한글/EOS는 R다.

잎 k는 field F∈{NONE,C,V,T}를 가진다. F=NONE은 BASE를 그대로 읽는다. 다른 field의 확률은 pF=(n_kz+64 p0F)/(N_kprefix+64)이며, C의 z=C/prefix는없음, V의 z=CV/prefix=C, T의 z=CVT/prefix=CV다. 나머지 두 field는 p0 그대로다. Q=(R_y+R_H pC pV pT)/2다. 입력 잎마다 하나의 F가 고정돼 있으므로 각 조건부 확률의 정규화로 합법 한글 질량 R_H를 유지한다. count0은 같은 baseline이며 반올림 오차만 허용한다.

이 prior는 같은 다른 문서의 자료에서 얻은 empirical hierarchy다. ROOT의 C count를 다시 쓰면 R prior 비중이 제곱으로 줄어드는 효과도 있다. 동일 자료의 prior/leaf 재사용을 독립 Bayesian 증거나 관계 공유만의 이득으로 부르지 않는다. PROP의 R·word-start C·pooled glyph·leaf count 모두 채점 문서를 제외하고, CONF는 PROP count만, 최종 A는 동결 구조의 count만 다시 센다.

count 덧셈은 고정 잎·field 안에서 exact Compose다. 서로 다르게 학습한 트리나 임의 구간 상태의 합성은 주장하지 않는다.

## 탐색과 채택

C_ONLY_TRUE는 NONE/C, JOINT_REL_TRUE/JOINT_ABS_TRUE/JOINT_REL_SHUFFLE/JOINT_REL_JAMO는 NONE/C/V/T를 같은 잎에서 선택한다. B134의 어절 PRESENT/HAN/LENGTH1~16/PROP 빈도 상위16 EXACT, 가장자리 VALUE와 RELATION을 그대로 쓴다. 공통 lexical8·VALUE12 예약 뒤 REL은 feasible 관계12, ABS는 균형 절대조건 최대12를 추가한다. 같은 후보 상한은 같은 언어·탐색 기회가 아니다. 동률은 고정 조건 순서와 NONE/C/V/T 순서다.

각 입력 mask에서 문서 제외 최종 Q의 손실을 가장 낮추는 field를 선택한다. 깊이2에서 예약된 root 분할과 그 두 자식의 최선1분할을 비교한다. global field를 고르는 ROOT_SELECT도 같은 출력 후보·prior로 평가한다. 이것은 전체 조건 언어의 전역 최적성 증명이 아니다.

설명비트는 B134 입력조건 설명+잎당field 선택2비트(C_ONLY는1비트)+트리1비트다. joint 채택 벌점은 설명+log2(split평가+1)+log2(field손실평가+1)이다. 물리적 저장량·유의성 증명이 아니며 TRUE/JAMO에 같은 논리 설명을 부과한다. ROOT_SELECT는3+log2(4+1)이다.

CONF에서 ROOT_SELECT는 field가 NONE이 아니고 BASE 대비gain>벌점,4/7문서양수·지원16 이상이면 채택한다. 조건 트리는 실제 입력 분할이 있고 모든 잎 CONF지원16 이상, BASE와 ROOT_SELECT의 원시 분포 모두 대비gain>벌점·두 비교4/7문서양수일 때만 채택한다. 거절하면 채택된 ROOT_SELECT 또는 BASE로 복귀해 공통 ROOT의 이득을 보존한다. 복귀 점수를 조건 학습의 이득으로 세지 않는다. 실제 분할·조건 종류·field를 따로 보고한다. RELATION 사용과 입력 분할은 서로 다른 항목이다.

조건과 field 고정 후 A에서 충분통계만 재집계한다. B에서 학습·채택·신뢰 갱신0이며 MODEL_FREEZE 이후에만 B 상태를 만든다. 결과를 보고 field·후보·seed·벌점·지원·깊이를 바꾸지 않는다.

## 강한 대조·전체 품질 관문

이전62모델+ROOT_SELECT/SOURCE_FULL/CONTEXT_FULL/PAIR_FULL/C_ONLY_TRUE/JOINT_REL_TRUE/JOINT_ABS_TRUE/JOINT_REL_SHUFFLE/JOINT_REL_JAMO의9개, 총71모델이다. SOURCE_FULL/CONTEXT_FULL/PAIR_FULL은 B134의 마지막/앞/두 어절 전체 주소를 그대로 쓰고, 동일baseline prior로 C/V/T 세 단계를 모두 posterior count로 바꾼 고정 비교군이다. 미등록 key는 BASE다. 이들은 새 suffix/cache 후보가 아니다. 기존 C-only 주소 대조만 이겨서 역할 조건 공유가 전체 주소 조회보다 우수하다고 주장하지 않는다.

주모델 index67 JOINT_REL_TRUE는 CONF의 실제 분할 채택과, 동치JAMO index15/52/61/70 및주모델67을 제외한 모든 대조보다 전체BPC .002 이상 개선,13문서 bootstrap2000회 seed13501의 최강대조 gain95%하한>0을 모두 요구한다. 사후 주모델 변경0이다. 통과해도 개발 범위의 제한적 양성이고 native 고유성·독립 최종·Transformer 성과가 아니다. TRUE와 JAMO 동치를 별도 보존하며, C_ONLY 대비 이득도 출력 선택 자유도와 count 용량의 차이를 포함한다.

## 독립 감사·합성

신규 생산 core/run을 import하지 않고 B134의 동결 독립 Unicode reference를 재사용한다. 부모8개·원문 역할·baseline·모든 예약 후보/잎별field손실·깊이2선택·CONF·A count·신규9모델의관측확률·문서품질관문을 재구성한다. 최초 두 적격 문맥에서 모든 합법 한글과 한글 질량,5제안의 목표 불변을 검사한다. 기존62모델은 저장 예측의 불변 확인이며 새 전수 재감사가 아니다.

합성은 두 역할 ('가','나')와('나','나')의96표본을 두묶음, 총192표본으로 둔다. 묶음V의 출력은 '가'/'거', 묶음T는 '가'/'각'이다. 48회 교대, 같은 역할쌍이 문서 하나에 함께 있고 문서는6개다. 균등 R·doc 제외 공통 C/V/T count에서 C_ONLY와JOINT를 각각 학습한다. C_ONLY가 같은C의 역할 차이를 구별하지 못하고 JOINT가V/T에서 각각 구별할 수 있는지 검사한다. 원문 부모fit·자연 품질·B133 원문 재학습으로 세지 않는다. 빈 prefix count는 BASE, 모든 합법 출력은 양수이고 질량 보존이어야 한다.

같은 연속 읽기 전용 레드팀을 사용한다. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%,GOAL 활성이다. 양성 합성·개발 BPC·검산을 전체 목표 달성으로 바꾸지 않는다.
