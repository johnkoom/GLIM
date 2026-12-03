# GLIM4-01 Predictive Error Clock 사전설계

## 구조 가설

GLIM 실행 비트 `b_t`를 하위 예측 `h_t`와 오류 `e_t=b_t XOR h_t`로 정확히
분해한다. 상위 상태는 매 비트가 아니라 `e_t=1`일 때만 갱신한다. 오류율이 `rho`라면
같은 8칸 상태가 평균적으로 raw 8비트가 아니라 약 `8/rho`비트를 건너본다.

이 구조는 임의 길이 역사를 무손실 보존한다는 주장이 아니다. 정확한 불변량은
`b_t=h_t XOR e_t`와 고정 크기 오류상태뿐이다. 의미 성능 주장은 오류시계가 같은
크기의 raw시계보다 다음 오류를 더 잘 예측할 때만 허용한다.

## 기존 계보와 경계

- GLIM3-66은 예측오차를 매 글자 dense 상태에 주입했다. 시계를 늦추지 않았다.
- 110L/115C/157/640은 놀람으로 쓰기나 장부를 선택했다. 오류 사건만으로 상위
  상태시간을 구성하지 않았다.
- 일반 predictive coding, HM-RNN, Skip-RNN과 넓은 발상은 겹친다. 따라서 이번 판은
  보편적 새 원리 주장이 아니라 GLIM 실행문법에서 오류시계가 실제로 유리한지 보는
  필수조건 판정이다.

## 단일 실험

- 데이터: `glim_61_corpus_cache_50m.npz`
- 하위 예측기: 첫 10M 문자에서 학습한 고정 order-20 bit count predictor
- probe 학습: 다음 train 400K 문자, 1회 통과
- 최종 시험: validation 첫 400K 문자
- 팔: canonical TRUE / 빈도대 SHUFFLE / 전역 TOKEN
- 비교: 같은 `2^18` float weight, 같은 8칸 `uint16` 상태, 같은 학습법
  - EVENT: 이전 예측오류 8개만 보존
  - RAW: 이전 raw bit 8개를 보존
- probe는 문장을 저장하는 장부가 아니라 고정 크기 feature-hashed 선형 오류예측기다.
  corpus가 커져도 parameter와 상태는 늘지 않는다.
- EVENT descriptor: 인과적으로 알려진 GLIM phase, 실제 bit, 오류 간격 log2 bucket
- RAW descriptor: 같은 phase와 bit, 간격 1
- 최종 bit 확률은 하위 hard prediction이 틀릴 확률을 probe가 보정해 구성한다.

## 사전 관문

모두 통과해야 구조를 살린다.

1. TRUE EVENT가 하위 예측기보다 문자 BPC `0.05` 이상 개선
2. TRUE EVENT가 matched RAW보다 문자 BPC `0.05` 이상 개선
3. 위 EVENT-RAW 격차가 SHUFFLE과 TOKEN보다 각각 `0.02` 이상 큼
4. TRUE의 최근 8개 오류가 덮는 중앙 raw span이 `64 bits` 이상
5. `b_t=h_t XOR e_t` 전수 복원오류 0
6. control codeword-length multiset 동일, parameter 동일, finite

실패하면 threshold·history·hash·학습률을 조정하지 않고 이 정확한 오류시계 후보를
종료한다. 결과 뒤에는 GLIM1~4 전체 실패사와 다시 종합 검토한 뒤 다음 가설 하나만
정한다. 이 판만으로 GLIM4-02나 완성 모델을 선언하지 않는다.
