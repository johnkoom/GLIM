# GLIM4-01 Hierarchical 128-bit Flow 사전설계

## 가설

10M에서 order-64 가변 실행 비트흐름은 문자 bigram을 `0.46030 BPC` 이겼지만 최근
약 2~3글자만 본다. 마지막 128 실행비트를 두 packed word로 직접 유지하고, 관측 count가
있는 경우에만 order-64 posterior를 order-128 posterior로 교정하면 장문 bitflow가 된다.

## 고정 연산

- 상태: `(older64, recent64)`, 매 bit마다 shift/carry.
- 주소: 두 word의 고정 `mix64` fingerprint. 문자 ID, embedding, hidden vector 없음.
- 부모: 봉인 713 order64/20 predictor.
- 학습: order128 zero/one integer counter.
- 읽기: `(count + beta * p64)/(total + beta)`, `beta=8`.
- calibration alpha: `0, 0.25, 0.5, 1`.

## 스케일 문

- 1M은 구현·방향 screen이고 초기 alpha가 작다는 이유만으로 종료하지 않는다.
- 동일 구조를 10M까지 올려 slope를 본다.
- 10M 통과: TRUE parent gain `>=0.15 BPC`, TOKEN/SHUFFLE 대비 TRUE `>=0.10`, finite,
  hash drop `<0.01`.
- 통과하면 exact legal grammar와 생성기에 결합한다. 실패하면 128/256 order 조정은 없다.
- GLIM4-02 승격은 여전히 금지한다.

