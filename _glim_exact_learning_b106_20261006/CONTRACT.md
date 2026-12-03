# B106 — 같은 부품 관계 학습을 정확한 계산 경로로 완결한다

상태: 실행 전 계약. B105 main 재개나 checkpoint warm-start가 아니다.

## LM 장점과 질문
초중종 관계의 관측오차를 여러 어절에 공유해 적은 관측으로 합법 조립 후보를 고른다. 단계②의 부품관계→공유 Credit→문맥선택→전체 원문 품질 연결이다. B105는 이 질문을 시간상한 때문에 채점하지 못했다. B106의 새 변경은 수학적으로 동일한 목적의 반복 계산을 줄이는 것이다. 계산 최적화만으로 품질·GLIM58 고유성·전체 LM 우위를 주장하지 않는다.

## 고정과 변경
B105의 다섯 모델 GLOBAL37/FIELD592/ADDITIVE925/JOINT4662/SHUFFLE592, 강한 B99 FIXED π, 후보·역할·과거조건·합법출력, FIT13/4718행20694기호, 기존 노출 TRAIN DIAG13/5664행24040기호, λ1 실제점수 분산 벌점, 초기0, L-BFGS-B gtol.001/ftol2.22e-16/maxiter10000/maxfun30000을 고정한다. 공유단위는 제공하고 점수만 학습한다. B105 일부 학습값은 초기화에 사용하지 않는다.

실제 변경: target GEN hit가 구조적으로 없는 FIT 행의 우도만 상수로 재사용하고, hit가 있는 행의 모든 valid 후보를 분모에 남긴다. 전체4718행의 q_FIXED 분산 벌점을 model projection의 고정 covariance 또는 sparse moments로 미리 합산한다. 매 반복에서 같은 손실·미분을 계산한다. 현재 확률이 작다는 이유의 제외, prior 행 제외, 정답을 이용한 생성 호출 정책은 금지다. NULL은 연산별 유지한다. FIELD_SHUFFLE에는 실제 shuffled feature compile을 사용한다. DIAG는 원래 grouped objective로 채점해 계산 변형의 품질 경로 혼입을 줄인다.

B105 warm FIELD 손실·미분 호출 3쌍은 중앙값 .375656초→.009557초였지만 준비·모든 학습·추론까지39배라는 가설은 세우지 않는다. B105 기본 FAST검사는 TRUE compile에서 다섯 projection을 검사했고, 별도 SHUFFLE 검사에서 실제 섞은 FIT 입력의 고정probe 동치도 확인했다. 완성 모델의 독립 전체 후보 검산은 B106에서 새로 수행한다.

## 실행 전 관문과 한도
CPU thread1, child main30초+audit30초, 누적60초, 최대512MiB. 모든 import/hash/컴파일/캐시 준비/최적화/파일/예측/실패/감사를 포함한다. 코드·보고서 작성시간은 별도다. 상한 실패는 보존하고 원래 main을 재시작하거나 상한을 늘리지 않는다.

optimizer success와 rawgradient∞≤.001를 별도로 기록하며 둘 다 통과해야 인증한다. 독립 원시 dense 후보식으로 전체 FIT의 우도·미분·분산벌점·zero FIXED·전체126상태 projection·FD·NULL/빈 valid를 확인한다. 새 캐시 계산은 원래 grouped 계산과 최종 파라미터에서도 대조한다. 실제 full five TRUE/SHUFFLE 학습 인증이 있어야 DIAG 품질을 판정한다. covariance 상쇄 오차로 원래 미분 인증과 충돌하면 IMPLEMENTATION_MISMATCH/미인증으로 보존한다.

전5모델이 완성된 뒤에만 동일 노출 DIAG를 한 번 채점하고, 모든 모델의 raw 원문 점수·문서 합·bootstrap·합법질량·동결hash를 독립 검산한다. primary FIELD가 FIXED/GLOBAL/SHUFFLE 각각 전체≥1bit 절약 및 문서 bootstrap1000/seed10001 95%하한>0, 생성 비복사≥20행/≥5문서가 필요하다. ADD/JOINT도 전부 보고한다. FIELD가 이 둘을 확실히 넘지 못하면 최적 공유입도라고 하지 않는다. 표본부족/미수렴/시간초과는 자연 무이득으로 바꾸지 않는다.

이 DIAG는 이미 노출된 개발자료이며 독립 새문서 검증이 아니다. 결과 후 seed/λ/입도/문턱을 바꾸어 같은 DIAG를 맞추지 않는다. 새 corpus/GPU/보호 CAL·TEST·HOLDOUT/외부 모델·교사·유료/봉인 해제는 없다. B93 EVAL 재선택·재학습·재평가 금지를 유지한다.

## 의미와 순차 위치
B106은 같은 과학적 질문을 실제 완료할 계산 기반이다. 이익이 있으면 다음 독립 일반화·동일 정보 JAMO/TOKEN 대조·전체 비용 질문을 구체화한다. 이익이 없으면 같은 조건에서 공유입도 가정을 제외하고 다음 모델 결정을 한다. 단순 코드 PASS를 관계 학습 성공으로 세지 않는다.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 최종 목표0%·활성. Transformer 비교 단계로 건너뛰지 않는다.
