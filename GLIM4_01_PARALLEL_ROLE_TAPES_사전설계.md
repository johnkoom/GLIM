# GLIM4-01 Parallel Role Tapes 사전설계

## 가설

가변 실행 비트열 하나는 최근 64비트 안에서 초·중·종 흐름을 서로 덮어쓴다. raw tape와
별도로 초성·중성·종성 실행비트만 각각 이어 붙인 세 persistent tape를 유지하면, 고정
문자 벡터 없이 더 긴 동종 역할 흐름을 보존할 수 있다.

## 연산

- 상태: `raw64`, `cho64`, `jung64`, `jong64` 네 packed bit tape.
- 입력: GLIM 가변 실행어의 실제 bit와 grammar role/position.
- 학습: raw suffix predictor를 부모로 고정하고, 세 role tape가 예측한 bit log-odds 잔차를
  관측 count로 학습한다.
- 결합: calibration에서 target-free 전역 alpha 하나만 선택한다.
- 출력: 먼저 전체 validation raw-bit BPC를 판정하고, 통과할 때만 합법 GLIM grammar
  projection과 생성기를 결합한다.

## 대조와 문

- TRUE/TOKEN/빈도대 SHUFFLE는 동일 codeword pair multiset, table budget, update 수를 쓴다.
- 1M smoke 뒤 10M 본판. 부모는 같은 713 `2^25` raw engine이다.
- 통과: TRUE가 부모보다 `>=0.10 BPC`, TOKEN과 SHUFFLE보다 각각 `>=0.10 BPC`, alpha>0,
  finite, exact codeword roundtrip.
- 실패 시 role tag, tape 폭, alpha를 조정하지 않고 종료한다.
- 통과 전 GLIM4-02 번호를 사용하지 않는다.

