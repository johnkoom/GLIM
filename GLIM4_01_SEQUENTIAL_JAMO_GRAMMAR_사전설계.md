# GLIM4-01 Sequential Jamo Grammar 사전설계

## 병목

GLIM64 field-conv는 TRUE/TOKEN을 약 1 BPC 구별했지만 64개 bit를 독립 Bernoulli처럼
선형 합산해 초·중·종 조인트를 만들지 못했다.

## 새 출력 알고리즘

field body는 유지하고 출력만 다음 exact-normalized grammar로 교체한다.

1. Hangul/special flag.
2. `P(초성 | context)`.
3. `P(중성 | context, 초성 GLIM bits)`.
4. `P(종성 | context, 초성 GLIM bits, 중성 GLIM bits)`.

각 후보는 학습 embedding이 아니라 고정 canonical GLIM component bit로 점수화한다.
TOKEN arm의 target 조각도 실제 문자 ID가 아니라 permuted GLIM frame을 decode해 얻는다.

## 100K gate

- 동일 body/channels/dilations/train schedule, 100K/800 step.
- 독립 field TRUE 7.63667보다 `>=0.75 BPC` 개선.
- exact bigram 6.01546과 격차 `<=0.75 BPC`.
- TOKEN-TRUE `>=0.15 BPC`, finite, strict checkpoint, open-vocabulary 합법 생성.

통과하면 동일 모델 400K 기울기를 연다. body까지 전면 교체된 것은 아니므로 아직 01이다.
