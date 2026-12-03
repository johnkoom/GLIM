# GLIM4-01 binary dilated bitflow circuit 사전설계

## 왜 새 몸통인가

표 장부는 1M/10M에서 크게 이겼지만 40M에서 개선폭이 줄었고, exact word·군집·형태 연결은 장거리 순개선을 만들지 못했다. 연결 의미를 고정 주소로 미리 정하려 한 것이 공통 실패다.

이번 판은 문자나 단어를 벡터로 바꾸지 않는다. **GLIM 실행 비트 1개가 들어올 때마다 이진 feature stream만 갱신**하는 학습 가능한 회로를 만든다.

- 입력: padding 없는 GLIM raw bitstream 한 줄. token ID/embedding/frame vector 없음.
- 몸통: 11개 causal binary convolution block. activation과 weight의 실제 forward는 `-1/+1`; 계산은 XNOR-popcount와 threshold로 치환 가능하다.
- dilation `1..1024`가 2,048 raw bits(약 100자)를 계층적으로 연결한다. attention/KV cache 없음.
- 봉인 order64 확률은 안전 바닥이며, 회로는 그 logit의 장거리 residual만 학습한다.
- full과 parameter-identical local control을 두 GPU에서 같은 seed/data/steps로 학습한다. local은 dilation 합이 143 bits뿐이다.
- float/STE는 학습기 시뮬레이터다. 통과해도 packed kernel 속도·전력 우월은 별도 증명 전 주장하지 않는다.

## 1M 판정

- train 1M chars, 1회 목표비트 노출에 가까운 1,200 updates, batch16, scored bits 1,024/update.
- calibration `val[512,500:525,000]`, test `val[525,000:575,000]`.
- 통과 후보: full이 order64보다 >=0.10 BPC 개선하고, 같은 파라미터 local보다 >=0.05 BPC 좋으며, calibration이 residual weight >0을 선택하고 finite.
- 첫 판은 TRUE 내부 장거리 생존검사다. 통과해야 SHUFFLE/TOKEN과 10M scaling을 실행한다.

