# B-11 공식 생략 논항의 원문 주소 유효성 재감사: 실행 전 계약

2026-09-30. B-10의 결과·기준을 소급 변경하지 않는 **새 입력 감사**다. B-10은 `#`/빈 offset을 원문 주소 오류로 취급해 `INPUT_INVALID`였고, DEV 진단에서 해당 필드가 반복되는 것을 확인했다. `#`의 언어학적 의미를 단정하지 않는다. 단지 해당 선행 표현은 원문에서 정확히 찾아 읽을 수 없으므로 이 평가의 정답에서 제외한다. 개별 HOLDOUT ZA 정답은 보거나 모델 설계에 사용하지 않았다.

## GLIM LM 이점 경로

원문만으로 앞선 표현과 술어의 조건부 관계를 학습·조회하고, GLIM 비트 구조의 공유/출력 연산이 자모·TOKEN·SHUFFLE보다 예측 품질 또는 총비용에서 유리한지 확인하는 ② 단계의 **평가 입력**을 만든다. B-8/9에서 관계 방향과 자연 사건 수가 병목이었다. 주석은 평가·감사 전용이고 후보 학습/입력/teacher에 쓰지 않는다. 이 작업 자체는 관계 학습, BPC, GLIM 고유성의 성공 판정이 아니다.

## 고정된 사건 정의

- 국립국어원 로컬 ZIP의 `NXML2502512313.json`과 `SXML2502512312.json` 전부를 `ijson`으로 문서 단위 스트리밍한다. 문서 ID의 `SHA256("GLIM-B10:"+id)` 첫 byte mod5==0인 기존 HOLDOUT 분할을 그대로 유지한다. 출력은 DEV 개별 gold와 HOLDOUT **모든 어절 질의의 ID/offset만**. HOLDOUT 개별 ZA 라벨·형태·해시는 쓰지 않는다.
- 하나의 사건은 ZA 생략 항목 하나다. 술어 어절 직후를 질의 시점으로 한다. 술어의 word ID·offset·표면을 `sentence.form`에 검증한다. 원문 선행 표현의 `sentence_id`, offset, 표면을 모두 검증한다. 복합 표현은 모든 성분이 유효하고 술어 이전에 관측됐을 때만 `causal_exact`다. 이전 문장 전용은 모든 성분이 앞 문장일 때만 센다. 미래/겹침은 `noncausal_future`다.
- `antecedent.form=="#"`이고 `begin==end==""`인 성분은 **원문 주소 없음** `unaddressable_placeholder`로 센다. 이 표기는 `sentence_id="#"`이거나 실재 문장 ID일 수 있다. 해당 성분을 원문 오류나 조회 가능한 정답으로 해석하지 않는다. 이 정확한 패턴이 아닌 출처 ID 누락·offset/표면 불일치는 `invalid_source`다. 술어 불일치는 `invalid_predicate`다. 한 사건에 여러 상태가 있으면 `invalid_predicate` > `invalid_source` > `unaddressable_placeholder` > `noncausal_future` > `causal_exact`로 분류해 배열 순서에 영향받지 않는다. 선행 배열 자체가 빈 사건은 `missing_antecedent`로 따로 센다.
- 모든 어절 끝을 잠재 질의로 세고, ZA 주석이 없는 SRL 술어 수를 운영상 음성 대조로 센다. 이는 진짜 음성 라벨이 아니다. 신문/대화, 단일/복합, 이전 문장/같은 문장도 분리한다.

## 사전 판정과 자원

- **기존 B-10 수치 관문 그대로:** DEV `causal_exact` ≥500, 서로 다른 문서≥100, 그중 모든 성분이 이전 문장인 사건≥100. 이 세 가지를 모두 만족하고, 진짜 ID/offset/표면 불일치(`invalid_predicate`+`invalid_source`)가 전체 사건의 5% 이하이면 `INPUT_GATE_PASS`. 불일치가 5% 초과면 `INPUT_INVALID`; 유효 표본 부족은 `INCONCLUSIVE_SAMPLE`. `#` 표식은 별도 총량으로 보고하고 유효 사건·오류 분자에서 제외한다. HOLDOUT에는 동일 검사를 적용하되 집계만 공개한다.
- 코드/계약/원본 ZIP SHA, 크기/CRC, 전체 사건과 offset/시간순서 독립 재계산을 보존한다. CPU 단일 child≤60초, 주 실행+독립 감사 합≤120초, working/private/commit≤256MiB. 한도 위반은 STOP. GPU·모델 훈련·외부 pretrained/teacher·봉인 실험 재실행 없음.
- 성공해도 ①100%(4/4) 완료, ②83%(5/6) 진행, ③~⑥0% 대기다. 이 입력 통과는 ② 관계 학습 성공으로 올리지 않는다.
