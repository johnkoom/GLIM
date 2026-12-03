# B123 비트 조건의 필드별 충분통계 공유

2026-10-07 실행 전 계약. B122의 시간 중단 이후 작은 CPU 계산 진단이다. B122 자연 학습·선택·B 평가를 재시작하지 않는다. 활성 기본 GOAL을 유지한다.

## LM 장점과 질문

여러 비트 조건을 탐색할 때 동일한 관측을 반복 집계하는 비용을 줄이면 같은 예산에서 관계 학습에 더 많은 증거를 쓸 여지가 있다. canonical58의 한 bit는 두 글자 frame의 초성·중성·종성 중 정확히 한 필드의 코드 조각에만 의존한다. 같은 필드를 읽는 여러 조건이 `(필드 조각, 다음 글자)` 충분통계를 공유하고 기존 공동 빈도를 그대로 재생할 수 있는지, 준비·조회·저장 비용이 일반 bit cache보다 나은지 검사한다. 자연 조건 발견·품질·전체 LM 비용은 이번 결과가 아니다.

9월9일 공동 빈도 비트면 집계와 CUBE는 가장 가까운 일반 집계 계보다. 당시 작은 자연 장부에서 TRUE58은 SCAN/CUBE보다 느리고 컸다. B75는 출력 count함수 DAG, B100은 같은 score의 action질량 합산을 검산했다. 이번은 완성 출력 count와 후보를 바꾸지 않고 다수 source bit의 반복 집계를 필드 CSR로 공유하는 새로운 비용 질문이다. 집계·통계 공유 자체를 최초 발명으로 부르지 않는다. 봉인된 자연 backend를 재실행하지 않는다.

## 고정 합성 입력과 질의

새 자연 자료 없음. seed12301, N4096의 합법 한글 source 두 frame를 균등 추출한다. frame0은 최신, frame1은 이전 글자. 목표는 별도 합법 한글이며 두 regime은 미리 고정한 target 후보256개/4096개다. 후보는 seed로 비복원 추출하고 목표 관측은 복원 추출한다. 합성 밀도이며 자연 예측력이나 일반화 자료가 아니다. 입력 원본 ordinal은 uint16로 저장한다.

두 frame의116개 native source bit 각각 value1 질의를 고정한다. root는53/111, 즉 각 frame 초성 길이의 최하위 bit다. 실제 encoder의11172합법 코드에서0/1 모두 있어야 실행한다. 처음 고려한0/58은 항상0이라 잠금·실행 전에 폐기했고, 원시 encoder에 근거해 비상수53/111로 확정했다. B122 부분 predicate·이득·선택을 읽거나 주입하지 않는다.

각 root=1에 다른 bit의0/1을 AND한2literal 질의를 모두 추가한다. 총116+2×115×2=576개 고정 질의이며 중복·상수·빈 지원도 그대로 유지한다. 문법 순서로 고정하고 지원·정답·시간을 보고 선별하지 않는다. 출력은 각 질의가 선택한 완성 목표 한글의11172정수 빈도와 그 보수 빈도다. 역할 marginal의 곱으로 공동 빈도를 만들지 않는다.

## 구현과 강한 대조

SCAN: 합법 source를 canonical 두 frame의 Python int로 준비해 질의마다 `(x&mask)==value`를 읽고 np.bincount로 목표 joint count를 만든다.

PACKED: 두 frame의 canonical uint64 배열에 직접 AND와 equality를 적용한다. Python128bit 반복이나 모든 bit cache 준비 없이 질의를 읽는다. JAMO는 같은 의미의 canonical 두 배열로 준비하는 비용도 센다.

BITCACHE: uint64 배열에서 벡터 연산으로 모든116개 Boolean source bit를 한 번 준비한다. 질의는 한두 배열을 AND한 뒤 np.bincount. 전역 목표 total을 공유해 보수 빈도는 정확한 정수 뺄셈으로 계산한다. 모든 방식에 같은 total 공유를 적용한다. SCAN보다 약한 예전 Python 구현만 기준선으로 쓰지 않는다.

FIELD_CSR: source를6개 필드의 exact fragment 식별자로 분해한다. 전역 관측과 고정 root53/111이 각각1인 관측의 `(필드fragment,target)` 정수 joint count를6개씩, 합18개 CSR로 집계한다. 단일 literal은 해당 필드의 fragment truth subset을 합한다.2literal은 지정 root의 조건부 장부에서 나머지 literal의 해당 필드 subset을 합한다. 고정 root가 두 개 다 포함되면53을 우선한다. 빈 질의도 exact0이다. 보수는 동일 total에서 뺀다. 질의별 전체 count장부를 저장하지 않는다.

CSR은 fragment offset uint32, 합법 목표 ordinal uint16, 빈도 uint16(N4096한도)을 저장한다. 합산 np.bincount의 weight는 float64지만 전체 빈도4096<=2^53이므로 모든 비음수 정수 덧셈이 exact이며 최종 uint32로 보관한다. overflow·음수·전체joint빈도·보수총량을 검산한다. 이 계약보다 큰자료의dtype안전성은 주장하지 않는다.

source 표현은 native58와 JAMO15(초성5/중성5/종성5) 두 가지로 같은 원문과 **같은 native query의 분할**을 실행한다. native는 프로그램 필드 조각을 직접 추출하고 exact 조각 lookup을 한다. JAMO는 ordinal 필드를 산술 분해하고 같은 canonical 조각 truth로 질의를 해석한다. 이는 의미가 같은 비용 대조이며 구조 제거 자연 학습 대조가 아니다. JAMO에서 native predicate를 읽는 데 필요한 fragment codec도 비용에 포함한다.

공통 원문 ordinal→source 표현 변환, 각 backend 준비,576query bank 조회, 실제 저장과 작동 상태로의 재로딩을 측정한다. 매번 준비·저장한 상태를 반납하고 파일에서 실행 가능한 상태로 복원한 뒤 질의를 수행한다. SCAN의 Python word 복원도 reload에 포함한다. native codec은68조각 uint64, 추가 exact lookup·offset·total·query plan·입력/feature/target를 각 backend의 실제 resident payload 및 Python 객체 크기에 센다. 준비 때만 필요한 buffer는 process peak로 포함하고, backend상태에서 반납한 raw input은 조회 resident로 중복 계산하지 않는다. 전체 파일 압축 크기와 배열 payload를 구분한다.

3회 기술 반복, 순서seed12302, 각 준비는 반복마다 새로 수행한다. query 결과 합계를 소비하며 count 생성·보수 작성 비용을 모두 포함한다. 결과 전체 hash는 별도 검산 pass에서 기록한다. 공통codec준비+표현변환+backend준비+저장+작동상태재로딩+한bank조회를 각 반복에서 합산한 뒤 중앙값을 전체 실행 문턱으로 쓴다. kernel만 성공으로 세지 않는다. FIELD_CSR가 같은 표현의 SCAN/PACKED/BITCACHE 세 기준선 대비 모두 총시간20%절감·객체크기 증가10%이내 또는 객체크기20%절감·총시간 증가10%이내를 두 regime 모두 통과하면 LIMITED_SYNTHETIC_EXACT_COST_SIGNAL. 그외 NO_GAIN_IN_SYNTHETIC_COST_SCOPE. 표현 간 source폭·encodedbyte차도 기록하며 native 고유 비용 우위는 동일 분할 JAMO 최강대조까지 따로 확인해야 한다. 전체 LM·전력·Transformer 우위 문턱이 아니다.

State는18 CSR·exact codec·질의 plan·joint total이며 의미 embedding이 아니다. Write는 고정관측의 비음수 빈도. Compose는 동결한 root/query의 충분통계를 같은 fragment/target 주소로 정수 합산할 수 있다. 이번은 두 shard의 동일 질의 통계합을 검산하지만 자연 온라인 Write·GC성능을 측정하지 않는다. Read는위 exact subset합, Credit/조건 발견은 이번 미실행. LegalOutput은 두 가지 joint count를 기존 양수 조건부 체인에 넣었을 때 합법 확률이 보존되는 부품 검사만 한다.

## 감사·자원·종료

독립 audit는 core를 import하지 않는다. raw 합성 fixture와 encoder로 모든11172코드·576조건의 원문 분할을 재구성해 Counter count hash를 대조한다. CSR의 각 row를 Counter로 직접 복원하고 shard 합·저장 roundtrip을 확인한다. 각regime 두 고정 질의의양쪽branch에 uniform 양수R(Hanmass .9)을 넣어11172양수 합법 출력 질량과 count→확률동치를 검사한다. 자연 BPC는 계산하지 않는다.

CPU본30초·감사30초·실패포함자식누적60초,256MiB,산출물64MiB,스레드1. 한도 초과 후 자동재시작·밀도/root/반복수/벌점수리 없음. GPU·teacher·유료·자연학습·B평가0. 원래B122잠금·부분결과·중단판정불변.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성. 계산검산PASS를관계학습완료로바꾸지않는다.
