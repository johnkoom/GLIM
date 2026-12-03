**공통 빈도의 일괄 읽기 — 2026-09-21 실행 전 계약**

사용자의 직전 ㄱㄱ는 공통 빈도를 후보마다 다시 조회하지 않고 한 번 조회해 재사용하는 CPU 부품 검사를 승인한다. 이전 정확 분해의 State/Write/Compose/Credit/LegalOutput과 자료는 고정하고 Read의 실행 방식만 바꾼다. 새 자료 학습, GPU, 외부 모델, 봉인된 suffix/cache/posting 실험은 포함하지 않는다. 메모리는 사건 한 번의 조회 안에서만 재사용하고 관측 갱신 이후로 캐시하지 않는다.

N(y), M(i,y), J(j,y)의 정확 공동빈도 표현과 C00=N-L-R+J, C01=R-J, C10=L-J, C11=J를 유지한다. 가설은 같은 y를 평가하는 64후보가 N과 75개 M을 한 번씩 읽어 공유하면 읽기 복원 비용이 줄어든다는 것이다. 75개 주변빈도 전체를 사건마다 사전 조회하는 단일 구현을 사전 지정한다. 결과를 보고 lazy/prefetch/벡터화/분기 재배치 변형을 추가하지 않는다.

비교군은 DIRECT_SCALAR, FACTORED_SCALAR, DIRECT_BATCH, FACTORED_BATCH_UNSHARED, FACTORED_BATCH_SHARED 다섯 개다. SCALAR는 기존 query 호출을 64개 모으고, BATCH는 함수 호출을 묶되 모두 같은 64개 (count,total) 쌍을 반환한다. DIRECT_BATCH에도 지역 변수와 일괄 루프를 주어 단순 호출 제거를 공유 고유 효과로 오인하지 않는다. FACTORED의 두 BATCH 구현은 같은 분기식과 반환형을 사용하며 N/M 조회 공유만 다르다. 모든 비교군은 같은 feature 추출, 같은 write 함수, 같은 출력 소비를 쓴다. TRUE와 TOKEN에 동일 최적화를 적용한다. TOKEN은 동일 조건 정보를 제공받는 실행 비용 대조다. SHUFFLE 신규 학습과 GLIM 고유 품질 주장은 하지 않는다.

자료는 고정된 WARM26문서의 13,184 HH 사건과 과거 TEST17문서의 6,838 HH 사건, 합계20,022개다. 후속 비한글/EOS 포함. 원래 과거 자료 재생이며 새 독립 일반화 시험이 아니다. 75개 조건과64개 후보, 순서, 원래 분기 총량, BASE, 신뢰도, 선택 경로는 고정한다.

검증: 매 사건의 갱신 직전에64후보의 count/total을 모든 구현에서 대조한다. WARM/FINAL 원본 전체 히스토그램과 미관측 출력0도 검산한다. 16,573개 동결 확률은 이전 FROZEN_REFERENCE와 대조한다. 독립 감사는 문자열로 읽은 비트와 직접 Counter로64조건부 장부를 다시 만들어 관측 전 질의를 확인한다. 별도 get 계측으로 dictionary 조회 횟수를 확인하고 타이밍에서는 계측하지 않는다.

타이밍은 워밍업1회+5회, seed20260921로10개 방법의 실행 순서를 섞어 기록한다. 입력 로딩은 공통 고정 준비로 따로 기록한다. codec/feature 변환, backend 생성, 64후보 read+write를 포함한 합계를 주 지표로 삼는다. 중앙값/min/max 및 각 회차를 보존한다. credit/score의 log 계산은 기존 부품 검사처럼 제외하므로 전체 LM 학습속도로 주장하지 않는다. 동결 단일후보 확률 읽기는 일괄 공유를 사용하지 않고 기존 query 경로를 그대로 유지하며 정확성과 읽기시간을 별도 확인한다.

공유 효과 문턱: 정확성 필수, SHARED가 UNSHARED보다 준비 포함 read+write 중앙시간10% 이상 감소하면 SHARED_READ_SIGNAL. backend 채택 비용 문턱은 추가로 DIRECT_BATCH보다 준비 포함 read+write10% 이상 감소, backend+codec 메모리10% 이상 감소, 동결 확률 읽기10% 초과 악화 없음이다. TRUE/TOKEN 각각 보고한다. 시간만 빨라지거나 임계 미달이면 해당 양성과 한계를 함께 기록하고 기준을 바꾸지 않는다. 독립성 가정, 신규 BPC, GLIM 소유권, Transformer 승리를 주장하지 않는다.

backend 메모리와 codec/metadata, raw/feature fixture, 일회성 shared 조회 배열을 따로 회계한다. 인메모리 개체 중복 제거 크기와 프로세스 peak를 혼동하지 않는다. dictionary get/write 수는 논리적 호출 수이지 CPU 명령 수나 메모리 버스 트래픽이 아니다.

예산: CPU 주실행150초, 독립감사60초, 수정 포함 누적240초, child peak256MiB. 별도 watchdog으로 강제 제한하고 실패 기록 보존. 입력/부모 구현/모델/목표/encoder/skill 해시 잠금과 종료 검증. 새 폴더 및 결과 보고서만 작성한다. 일반 구현 오류 수정은 승인 범위 안에서 기록하고 남은 예산으로 검산하며 실험 기준/자료/후보를 바꾸지 않는다. 이번 실행 성과로 순차 단계②83%, ③~⑥0%·대기를 올리지 않는다.
