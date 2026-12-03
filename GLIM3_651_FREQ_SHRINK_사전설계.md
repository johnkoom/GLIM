# GLIM3-651 Frequency-Adaptive Structural Shrinkage 사전설계

## 발명 질문

648의 안전 조립 prior를 인공 OOV가 아니라 모든 희귀 token에 적용하면, token-ID
embedding의 표본분산을 줄여 전체 heldout BPC를 크게 낮출 수 있는가?

## 입력

```text
alpha(n) = 0.20 / sqrt(1 + n/100)
e(x) = LN(e_token(x) + alpha(count_train(x)) * W * code(x))
```

`W`는 0으로 초기화하므로 네 팔의 step0 logits는 bit-exact하다.

- BASE: code row 0
- TRUE: 실제 GLIM58
- TOKEN: token ID별 고정 랜덤58
- SHUFFLE: 빈도대 안에서 GLIM58 소유권 순열

모든 팔은 같은 token embedding·projection·body·dense joint head·파라미터·초기값을
쓴다. 고빈도일수록 prior가 자동으로 줄며 alpha를 학습/튜닝하지 않는다.

## 사망 게이트

10M/300step 1시드 전체 heldout에서:

```text
BASE - TRUE >= 0.030 BPC, paired-window CI lower > 0
TOKEN - TRUE >= 0.015 BPC, paired-window CI lower > 0
SHUFFLE - TRUE >= 0.015 BPC, paired-window CI lower > 0
step0 error 0, finite, same params
```

통과 때만 3시드와 40M/1200step 유지율로 간다. GLIM2 LateLex와 달리 token-ID
embedding을 빈도 기반 구조 prior로 수축하며, 동일용량 TOKEN/SHUFFLE 통제가 있다.
외부 pretrained model·weight·embedding·teacher는 없다.
