# GLIM4-01 Executable Grammar Model 사전설계

## 목적

40M에서 검증된 order-64 가변 GLIM 실행 비트흐름과 exact legal grammar를 학습 후 버리는
감사 스크립트가 아니라 저장·strict load·연속 생성 가능한 하나의 모델로 봉인한다.

## 모델 계약

- 학습 입력은 가변 GLIM 실행 bit stream.
- 상태는 packed recent64와 integer zero/one counters.
- 출력은 11,172 합법 한글과 말뭉치 special 13개의 prefix-free GLIM grammar.
- 문자 ID embedding, hidden vector, 외부 pretrained model/weight/teacher 없음.
- 40M, table `2^26`, validation 200K. 기존 raw TRUE `3.88826455`와 재현 오차 `1e-12`.
- open-address table은 사용 row만 key-sort해 sparse checkpoint로 저장한다.
- 저장 직후 메모리 모델을 버리고 strict load한 checkpoint로 prompt 생성한다.

## 완료 문

- raw BPC 재현, sparse/full 일치, checkpoint key/dtype/shape/SHA, finite/legal probability,
  모든 생성문자 legal, prompt 뒤 64자 sample 및 greedy 생성.
- 생성 품질은 별도 정성 보고한다. 문장이 부자연스러우면 알고리즘 성능과 모델 완성은
  인정하되 언어 생성 품질은 미완성으로 남긴다.
- 이 단계만으로 GLIM4-02 승격하지 않는다.

