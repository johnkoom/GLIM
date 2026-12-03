# GLIM4-01 -> 02 GLIM Field Convolution 사전설계

## 구조

- 입력: canonical fixed GLIM64 frame의 64 bit와 인접 frame XOR 64 bit.
- 상태: `[time, GLIM-bit-position, channel]` field. bit 위치 축을 모든 layer에서 보존한다.
- 연산: time-causal 2D convolution. 시간과 인접 GLIM bit 위치만 국소 결합한다.
- 출력: 64개 다음-frame bit logit.
- 문자 확률: 학습 embedding/head 없이 후보 GLIM64 bit 행렬과 곱해 정확 softmax한다.
- token ID는 corpus/frame table 조회에만 쓰고 모델 입력·출력 parameter로 쓰지 않는다.

일반 token embedding으로 첫 layer에서 GLIM을 지우는 CNN이 아니다. raw bit와 XOR field가
모든 residual block의 공간축으로 남는다.

## 100K gate

- 동일 train/cal/test 100k/25k/25k, 외부 모델·weight·embedding·teacher 없음.
- TRUE와 전역 TOKEN code 재배정을 동일 init/schedule/params로 두 GPU에서 학습.
- exact bigram 대비 TRUE `>=0.25 BPC`.
- TOKEN 대비 TRUE `>=0.15 BPC`.
- 기존 boosted 100K `6.81518`보다 우수, finite, 합법 frame 생성.

통과하면 연산과 모델이 모두 바뀐 것이므로 GLIM4-02로 승격한다. 실패하면 field-conv
폭·깊이·커널 인접조정 없이 폐기한다.
