# B-14 인과 술어 이전 첫음절 손실의 관계 위치 검증 · 실행 전 계약

2026-09-30 · B-12/B-13b의 **고정 모델을 평가만** 한다. B-12 EVAL 전체 점수와 B-13b 화제 대조를 이미 본 개발 자료이므로 이 결과는 최종 블라인드 증거가 아니다. B-11의 잠긴 HOLDOUT 개별 원문·ZA는 계속 보지 않는다.

## GLIM LM 이점과 검사 고리

목표는 과거 표현을 방향 있게 기억해 **관계가 실제 필요한 위치**의 관측 전 다음 출력 분포를 개선하고, 이후 canonical GLIM58의 구조 공유/비용을 자모·TOKEN·SHUFFLE와 비교하는 것이다. B-12는 모든 한글 시작 어절에서 최신 주체 상태의 신호를 봤으나 B-13b는 첫 주체 고정 화제 상태를 못 이겼다. 이번에는 B-11 DEV에서 원문 주소와 시간순서가 검증된 생략 논항의 **술어 어절 첫음절을 보기 직전**에 최신 상태가 첫 화제보다 유리한지 판별한다. 새 모델 훈련이나 노브 선택을 하지 않는다.

## 입력·정렬·대조

- 원본 ZIP의 신문·대화 JSON을 문서 순서로 스트리밍한다. B-10 HOLDOUT과 B-12 FIT/TUNE 문서는 문서 ID만 확인해 넘어가고, B-12 EVAL 문서의 sentence.id/form만 객체화한다. B-11 DEV_CASES.jsonl의 causal_exact 술어 sentence_id/begin만 **평가 정답**으로 읽는다. ZA/MP/SRL/DP/WSD는 모델 입력·학습·선택에 쓰지 않는다.
- sentence.form의 공백 어절 시작 offset이 B-11 술어 begin과 정확히 같고 첫 코드포인트가 현대 한글 완성형인 경우에만 관계 술어 양성(POS)으로 정렬한다. 그 외 ZA 술어 사건 위치(OTHER_ZA)와 나머지 원문 한글 어절 시작(BACKGROUND)을 분리한다. 하나의 술어에 복수 생략 사건이 있어도 위치는 한 번만 센다. 양성 원본/정렬/누락 건수를 보존하며 누락을 성과로 계산하지 않는다.
- B-13b MODEL.pkl의 BASE, CURRENT, FIRST, PREVIOUS 계수와 이미 TUNE에서 고른 가중치(CURRENT .25, FIRST .25, PREVIOUS .25)를 그대로 쓴다. 각 원문 토큰을 **읽기 전에** 확률을 기록하고, 읽은 뒤에만 역할 상태를 갱신한다. B-13b EVAL_EVENTS와 전체 손실을 완전 재현하지 못하면 IMPLEMENTATION_MISMATCH다. 타깃은 11,172-way 합법 완성형 첫음절의 bit/위치이고 전체 LM BPC는 아니다.
- POS와 BACKGROUND에서 FIRST−CURRENT 손실 차이(양수면 CURRENT 우세), 그 차이의 POS−BACKGROUND 상호작용을 보고한다. 신문/대화, POS 문서 수, 상태 활성, 잃은 정렬도 보고한다. BACKGROUND는 완전한 비관계 gold가 아니라 **주석상 유효 ZA 술어가 아닌 운영상 대조**다.

## 사전 판정과 자원

- 정렬 POS≥500개, 서로 다른 EVAL 문서≥30이 입력 관문이다. 미달은 INCONCLUSIVE_SAMPLE. 통과한 경우 POS에서 CURRENT가 FIRST보다 ≥0.010 bit/위치 좋고, POS−BACKGROUND 상호작용도 ≥0.010이며, 둘의 문서 paired bootstrap 95% 개선 하한이 모두 0 초과해야 RELATION_SITE_SIGNAL이다. bootstrap은 장르별 문서 수를 보존해 문서 재표집 1,000회(seed 1410), 2.5% 분위수 하한이다. 일부 양성만 있으면 LIMITED_SIGNAL, 둘 다 없으면 NO_RELATION_SITE_GAIN. 어느 경우도 현재 모델의 조회 시점 탐지 성공, GLIM 고유 기여, 전체 LM 승리는 아니다.
- 원본 ZIP·B-11 DEV_CASES·B-13b MODEL/RESULT와 계약/코드 hash, 정렬 ID/offset 집계, 평가 행·문서 손실, 독립 재계산을 보존한다. CPU 단일 child≤60초, 주 실행+독립 감사 합≤120초, working/private/commit≤256MiB. 한도 도달 시 STOP. GPU/외부 모델/봉인 재실행 없음.
- 현재 ①100%(4/4) 완료, ②83%(5/6) 진행, ③~⑥0% 대기. 이 개발 위치 분석만으로 단계율을 바꾸지 않는다.
