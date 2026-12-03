# GLIM4-02 PCBR 자연 word-start 실험 후 근본 재감사

작성일: 2026-08-27  
판정: `KILL_NATURAL_WORDSTART_VARIANT__PRESERVE_SYNTHETIC_REGISTER_ONLY`

## 봉인 결과

- TRUE PCBR `9.470541` vs TRUE LOCAL `9.470063` target BPC.
- 전체문자 환산 이득 `-0.000105 BPC`: PCBR이 근소하게 더 나쁘다.
- TRUE FIFO 대비 이득은 전체문자 환산 `+0.012782 BPC`로 승격선 `+0.05` 미달이다.
- SHUFFLE/TOKEN에서도 PCBR은 LOCAL보다 각각 `-0.016239 / -0.007569 BPC` 나빴다.
- ZERO MEMORY, RESET EACH WORD, POSTFIX PERMUTE, CONTENT PERMUTE의 전체문자 악화는
  `0.006895 / 0.000256 / 0.003274 / 0.004233 BPC`로 네 인과문을 모두 실패했다.
- TRUE address write는 `80.69% / 0% / 19.30% / 0.002%`로 사실상 두 칸에 붕괴했다.
- 적용질량, finite, exact grammar audit, legal mass, strict checkpoint reload는 통과했다.

따라서 수치 실패가 구현 오류나 저장 오류 때문이라는 증거는 없다. 자연 PCBR word-start
가설 자체가 봉인 조건에서 실패했다.

## 무엇은 살아 있고 무엇이 죽었는가

살아 있는 것:

- 합성 과제에서 `주소 -> 분리 cell -> 값 복원` 결속기관은 정확히 작동한다.
- 자연 시험에서도 TRUE LOCAL은 길이일치 SHUFFLE LOCAL보다 target BPC가 약 `3.445` 낮다.
  canonical GLIM 배열은 이 문법 decoder의 국소예측에 실제 정보가 있다.

죽은 것:

- 자연 어절의 마지막 음절이 소수의 예측 주소로 스스로 분해된다는 가설.
- 그 주소에 raw content를 보존하면 다음 어절 첫 음절 의미예측이 커진다는 가설.
- 데이터만 늘리면 현재 PCBR의 기울기가 살아날 것이라는 스케일링 가설.

## 근본 실패 원인

### 1. 합성판에는 query가 있었고 자연판에는 없었다

합성판은 정답을 읽을 주소가 입력에 명시돼 있었다. 자연판은 postfix로 **쓰기 위치**만
정하고 네 cell을 전부 linear readout에 펼쳤다. 어느 과거 관계를 지금 읽어야 하는지
정하는 query 연산이 없다. 따라서 자연판은 full PCBR direct-read가 아니라 학습형
분류 cache다. 이번 결과가 죽이는 범위도 이 word-start cache 변형까지다.

### 2. 현재 내용을 쓴 뒤 즉시 읽어 local 정보를 중복했다

현재 어절의 content를 cell에 쓴 다음 다음 어절을 예측한다. 그런데 local 입력에 이미 현재
어절 마지막 4음절이 있다. 짧은 어절에서는 새 cell 내용 대부분이 local과 겹치고, 같은
주소의 이전 값은 예측 전에 덮어쓴다. 남는 이득원은 다른 주소에 우연히 남은 과거뿐이다.
RESET EACH WORD 악화가 `0.000256`뿐인 것이 장기상태가 사실상 쓰이지 않았다는 직접 증거다.

### 3. postfix 구조는 역할주소와 같지 않다

초중종 비트는 음절구조를 규칙화하지만, 그 자체가 주제·대상·원인 같은 의미역 주소를
보장하지 않는다. next-word 한 개의 약한 손실로 4-way hard route를 식별하려 하자 두 cell이
죽고 한 cell이 80.69%를 먹었다. 이건 주소 수나 LR 튜닝 문제가 아니라 **주소의 식별 가능성**
문제다.

### 4. 저장기관은 만들었지만 사고기관은 없었다

PCBR은 raw GLIM content를 보존했지만, 여러 어절의 관계를 새로운 예측 규칙으로 바꾸는
비선형 상태전이/조합 연산은 없다. 최종 linear readout은 복사형 합성 과제에는 충분하지만,
자연어의 의미 연결을 만드는 몸통은 아니다. RWKV/xLSTM 계열이 작동한 핵심은 과거 원문을
그대로 보관해서가 아니라 다층의 학습 가능한 상태전이로 통계 규칙을 가중치에 압축한 데
있다.

### 5. 이전 실패와 같은 뿌리다

- `GLIM4_01_WORD_CONNECTION_BIT_TRANSDUCER_1M.json`: 추가 연결문맥의 순이득이 작고 두 번째
  어절은 악화했다.
- `GLIM4_01_PERSISTENT_MORPHOLOGY_CONNECTION_TRANSDUCER_1M.json`: persistent morphology가
  local보다 악화했다.
- `GLIM4_01_MORPHEME_SEAM_FLOW_INDUCTION_1M.json`: seam 자체 순이득이 0 근처였다.
- `GLIM4_01_ADAPTIVE_STRUCTURAL_SUFFIX_INDUCTION_1M.json`: suffix 구조 신호는 있었지만 총
  예측이득과 TOKEN ownership 문을 못 넘었다.

공통 원인은 `한글 구조 신호가 존재함`에서 곧바로 `그 구조가 자연 의미의 주소임`으로
건너뛴 것이다. GLIM 구조는 좋은 연산 재료지만 의미주소 완제품은 아니다.

## 다음 기본 가설의 필수조건

다음 후보는 postfix를 주소라고 미리 가정하지 않는다. 먼저 raw GLIM bitstream 안에서
학습 가능한 **상태전이 연산**이 다음 세 기능을 함께 만들어야 한다.

1. 어떤 비트관계를 보존할지 결정한다.
2. 현재 흐름이 과거의 무엇을 요구하는지 query를 만든다.
3. 읽은 관계를 다음 합법 GLIM 공동분포로 변환한다.

고정 suffix table, address 수 변경, controller 폭/LR/epoch 재탐색은 금지한다. 새 후보는
합성에서 `명시 query 제거`, `미관측 조합 일반화`, `같은 상태폭 대조`를 먼저 통과해야 한다.
그 전에는 자연어 재실험과 스케일링을 열지 않는다.

## 산출물

- 계약: `GLIM4_02_PCBR_NATURAL_WORDSTART_GATE_CONTRACT_2026-08-27.md`
- 코드: `GLIM4_02_PCBR_NATURAL_WORDSTART_GATE_LOCAL.py`
- 결과: `GLIM4_02_PCBR_NATURAL_WORDSTART_GATE_RESULT_2026-08-27.json`
- 체크포인트: `GLIM4_02_PCBR_NATURAL_WORDSTART_MODELS_2026-08-27.pt`

