# GLIM4-01 Bit Analogical Transport 사전설계

## 발명 가설

세 글자 `a,b,y`에서 canonical GLIM58 관계를 직접 계산한다.

- 문맥 관계: `r = GLIM(a) XOR GLIM(b)`
- 후속 연산자: `d = GLIM(b) XOR GLIM(y)`

학습은 `(GLIM(b)의 부분주소, r의 부분주소) -> d의 58개 bit`를 센다. 추론은 현재
`GLIM(b)`에 학습한 `d`를 적용하고, 모든 합법 한글 후보를 정확 정규화한다. 문자 ID는
데이터 배열 위치에만 쓰며 관계키·후속연산·후보점수에는 넣지 않는다.

## 680/688과 다른 점

- 680은 부분주소에서 다음 문자 ID를 직접 조회했다.
- 688은 완성된 11,172개 관계 tuple을 다음 관계 tuple로 예측했다.
- 이번 판은 GLIM 관계를 58개 bit 연산자로 분해하고, 상보적인 부분주소 증거를 결합한 뒤
  현재 GLIM 코드로 후속 문자를 운반한다.

## 고정 계약

- train/cal/test: 100k/25k/25k 문자.
- 바닥 모델: train-only exact character bigram, beta 16.
- 관계 장부: support 4, beta 32, tau 32.
- 주소: `relation_full`, `current_CJ`, `current_JT`, `current_CJ+relation_T`,
  `current_JT+relation_C`, `current_CT+relation_J`.
- 결합 alpha만 calibration에서 `[0,.125,.25,.5,.75,1]` 중 선택한다.
- TRUE/빈도대 SHUFFLE/전역 TOKEN은 같은 fixed GLIM58 코드쌍 멀티셋을 쓴다.
- 외부 모델·weight·embedding·teacher 없음. GPU 없음.

## 대격차 게이트

- exact bigram 대비 TRUE `>=0.25 BPC`, paired CI95 low `>0`.
- TOKEN 및 SHUFFLE 대비 TRUE 각각 `>=0.15 BPC`, paired CI95 low `>0`.
- TRUE alpha `>0`, 모든 확률 finite, 코드 멀티셋 보존.

하나라도 실패하면 모델을 만들지 않고 analogical transport를 폐기한다.
