# B-18b 마지막 6어절 국소 역할 창의 TUNE SRL 평가 · 실행 전 계약

2026-09-30 · [B-18 FIT 결과](../_glim_srl_surface_precision_b18_20260930/RESULT.json)에서 raw 주체·대상 후보가 같은 공식 SRL argument span에만 들어가는 사건이 많았다. 이는 다른 절의 조사 표현을 현재 마지막 술어와 섞을 가능성을 가리킨다. **FIT 결과를 보고 세운 단일 새 가설**을 B-12 TUNE 문서에 고정 실행한다. EVAL/HOLDOUT 원문·개별 SRL/ZA는 객체화·집계·출력하지 않는다. 공식 SRL은 평가 전용이다.

## LM 목표와 인과 경로

GLIM의 비트 관계장부가 자연 원문을 예측·저비용 조회하려면 Write가 같은 술어의 서로 다른 논항을 올바로 결속해야 한다. 인과적 raw 국소 창이 잘못된 절 혼합을 줄이면서 의미 있는 사건 질량을 남기는지 확인한다. 통과해도 GLIM 비트 품질/비용 우위나 전체 LM BPC가 아니라 ② 사건 Write 후보의 입력 개선이다. 그 다음 원문 손실과 TRUE/JAMO/TOKEN/SHUFFLE을 따로 검증한다.

## 고정 한 후보와 대조

- 원본 국립국어원 다층 분석 ZIP의 신문/대화 TUNE 문서에 B-18의 SRL 유효 span 및 정렬 기준을 그대로 적용한다. `BROAD`는 B-17/B-18의 현재 원문 규칙(마지막 술어 앞 문장 **전체**에서 마지막 조사 표면 S/O)이다.
- `LOCAL6`은 술어 후보와 정규화 규칙을 유지하되, **술어 직전 최대 6개 공백 어절 안에서만** 마지막 S/O 조사 표현(조사 제거 뒤 길이≥2, 서로 다름)을 찾는다. 미래 문장이나 공식 주석, 후보의 실제 정답은 사용하지 않는다. 후보가 없으면 사건을 쓰지 않는다. 6 이외의 폭/접미/스무딩을 실행 후 시험하지 않는다.
- 두 팔을 **같은 TUNE 문서·문장**에서 평가한다. raw 술어 시작 offset이 유효 SRL predicate와 맞는 사건 중 S/O가 서로 다른 gold argument span에 완전 포함되는 `both_distinct` 비율과, 문장 마지막 SRL 술어의 명시 AGT+THM 기회 전체 중 raw 사건이 두 개의 서로 다른 gold argument를 포착하는 비율을 기록한다. SRL 없음은 거짓으로 세지 않는다. 장르별 문서/사건, raw event 발동량, 주석 누락/무효, B-18과 같은 label 분포를 보존한다.
- 문서 paired bootstrap 1,000회(seed 1810)로 `LOCAL6 both_distinct 비율 − BROAD 비율` 95% 구간을 계산한다. 각 재표본은 동일 문서를 두 팔에 쓰고 비율의 분모를 사건 수로 다시 합한다. 다른 분할에서 본 FIT의 B-18 수치를 TUNE 성능으로 대체하지 않는다.

## 사전 관문

TUNE LOCAL6에서 SRL 술어와 맞는 raw 사건≥100개/≥30문서가 표본 관문이다. `LOCAL_SCOPE_WRITE_SIGNAL`은 LOCAL6의 both_distinct 비율≥40%, BROAD 대비 절대 개선≥0.10, 문서 bootstrap 개선 하한>0, gold-core 포착률≥20%를 모두 요구한다. 미달은 `LOCAL_SCOPE_NO_CONFIRMED_GAIN` 또는 표본 부족 `INCONCLUSIVE_SAMPLE`. 조건부 정렬률 상승만으로 모델 예측이 성공했다고 하지 않는다. 한쪽에서만 발동한 사건과 두 팔 공통 사건의 비율을 따로 보고, 단순히 어려운 사건을 버려 점수가 올라간 선택 편향을 숨기지 않는다.

CPU 본실행≤60초/256MiB, 독립 감사≤60초/256MiB, 누적≤120초. watchdog 강제. 실행 전 ZIP·B-18 코드/결과·본 계약/코드 hash를 잠근다. 감사가 별도 원문 추출로 BROAD/LOCAL6와 SRL offset·집계·bootstrap·관문을 확인한다. GPU·외부 pretrained/teacher·주석 학습 없음. 단계율은 ①100%, ②83%(5/6), ③~⑥0%·대기다.
