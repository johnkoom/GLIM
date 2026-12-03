# GLIM4-02 GAST 자연 train-only 적용량 상한 계약

작성일: 2026-08-27  
상태: `SEALED_ONE_TRAIN_ONLY_CROSSFIT_AUDIT`

## 질문

합성에서 복구된 작은 `GLIM phase clause -> PUSH/POP -> raw attribute stack -> legal joint
residual`이 자연 한국어 전체 다음글자 분모에서도 큰 신호를 갖는가?

자연 모델 학습이 아니라 **현재 GAST 가족의 적용량 상한**만 잰다.

## 봉인 자료와 split

- 자료: `GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz`의 `train`만 사용.
- bigram local fit: train `[0, 2,000,001)`.
- program induction: train `[2,000,001, 2,100,002)`의 100,000 transition.
- untouched train cross-fit evaluation: train `[2,100,002, 4,100,003)`의 2,000,000 transition.
- `val`은 읽거나 점수화하지 않는다.

## 고정 후보공간

- 초성 payload bit 16 x 중성 payload bit 10 = 160 cross-phase pair.
- 각 2-bit code 중 서로 다른 PUSH/POP code = 12 mapping.
- operator 4개: `TOP`, `TOP_CHO_BELOW_JUNG`, `BELOW_CHO_TOP_JUNG`, `XOR`.
- 총 7,680 program/arm. 후보수 변경 금지.
- action guard는 synthetic와 같은 `jong_present`, stack reset은 원문 newline, 최대 depth 256.
- stack frame은 raw assigned GLIM58 character이며 이전 Hangul만 PUSH한다.

## 출력과 기준선

- local baseline은 fit fold의 smoothed full-character bigram이다(`beta=32`).
- stack은 유효할 때 한 legal vocabulary character에 fixed `lambda=0.05` residual을 준다.
- 나머지 확률은 local joint에 그대로 남으므로 매 위치 정규화된다.
- 모든 evaluation transition을 분모에 포함한다. query/형태소/역할 위치 선별 금지.

## 대조

- TRUE canonical assignment.
- 같은 codeword multiset을 선택빈도 근접·길이 안에서 derange한 SHUFFLE.
- 같은 codeword multiset의 full random TOKEN assignment.
- 세 arm은 독립적으로 같은 7,680 후보에서 induction program을 고른다.

## 봉인 판정

아래가 evaluation cross-fit에서 모두 참일 때만 자연 학습 한 번을 연다.

- TRUE full-stream gain over local `>= 0.10 BPC`.
- TRUE gain - strongest control gain `>= 0.05 BPC`.
- TRUE valid stack prediction 적용질량 `>= 5%`.
- TRUE valid prediction exact `>= 50%`.
- finite, probability mass error `<=1e-12`, split/hash/multiset/derangement audit 통과.

하나라도 실패하면 GAST 자연축을 종료한다. lambda, depth, pair, operator, reset, smoothing을
바꿔 재시험하지 않는다.

## 주장 경계

통과해도 full LM, RWKV/Transformer 우위, 세계 최초를 뜻하지 않는다. 실패하면 합성
attribute stack은 보존하되 자연 한국어의 큰 범용 사고기관 후보로는 쓰지 않는다.
