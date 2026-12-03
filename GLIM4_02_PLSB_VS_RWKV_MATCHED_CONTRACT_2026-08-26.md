# GLIM4-02 PLSB 대 RWKV 공정 성능검증 계약

날짜: 2026-08-26  
상태: 봉인 후 단일실험

## 질문

동일한 GLIM 실행 선택비트, 동일한 81선택사건 지연 조립시험, 동일한 학습 표본·배치순서·
optimizer step에서 PLSB 스파이크 몸통이 RWKV time-mix 몸통보다 실제로 잘 일반화하는가?

자연어 우위는 이번 시험의 질문이 아니다.

## 고정 팔

- `PLSB_TRUE`: 기존 봉인 checkpoint strict load
- `PLSB_SHUFFLE`: 기존 봉인 checkpoint strict load
- `RWKV_TRUE`: 이번에 scratch 학습
- `RWKV_SHUFFLE`: 이번에 scratch 학습
- 각 TRUE의 `RESET`: 목표문자 직전 상태 초기화 인과절제

## 공정 조건

- GLIM 문법, train/test 조합, distractor, target mask, TRUE/SHUFFLE mapping은 기존 결과와
  SHA까지 완전히 같아야 한다.
- 학습은 80 epoch, 480 optimizer step, batch 64, AdamW, LR 0.002로 고정한다.
- PLSB 64-state와 RWKV 44-state의 trainable parameter 차이는 2% 이하여야 한다.
- RWKV는 GLIM2의 핵심 time-mix 식을 쓰되 입력·출력은 PLSB와 동일한 `(q,b,boundary)`
  사건과 query-before-observe 계약을 쓴다.
- 두 RWKV 팔은 초기 state_dict가 완전히 같아야 한다.
- 튜닝, seed 추가, 중간판정 후 재실행은 금지한다.

## 정확성 문턱

- 부모 PLSB exact/performance gate 전부 PASS
- 부모 checkpoint SHA256 일치 및 strict load
- 재생성 데이터 SHA256이 부모 결과와 일치
- 부모 PLSB 재평가 BPC 오차 1e-9 이하
- RWKV 현재 비트 누출 0, 단독/배치 오차 1e-6 이하, finite
- TRUE/SHUFFLE optimizer step 동일

## 판정

- `PLSB_ACCURACY_WIN`: PLSB held-out target BPC가 RWKV보다 0.10 이상 낮고 정확도도 높음
- `RWKV_ACCURACY_WIN`: RWKV BPC가 0.10 이상 낮고 정확도도 높음
- 그 외 `MIXED_OR_TIE`

별도로 기록하되 승패와 섞지 않는다.

- TRUE-SHUFFLE GLIM 소유권
- RESET 악화량
- 추론 forward latency, choices/s, 학습 forward+backward latency와 CUDA peak memory

현재 PyTorch GPU 속도는 뉴로모픽 전력효율 증거가 아니며, 합성 승리는 자연어 승리가 아니다.

## 부모 봉인물

- `GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL.py`
- `GLIM4_02_PLSB_SYNTHETIC_RESULT_2026-08-26.json`
- `GLIM4_02_PLSB_SYNTHETIC_2026-08-26.pt`
- `GLIM4_02_PLSB_POST_SYNTHETIC_WHOLE_HISTORY_AUDIT_2026-08-26.md`
