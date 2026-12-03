# GLIM3-650 DOVG 사전설계

## 발명 질문

649의 실패는 구조 codebook을 모든 known output에 강제한 간섭이었다. dense known
head는 그대로 두고 구조 head가 처음 보는 ㅋ row에만 확장 질량을 주면, known LM을
보존하면서 실제 OOV target을 생성할 수 있는가?

## 알고리즘

body 뒤에 dense joint head와 58-bit address head를 함께 학습한다. train에서는 두
head 모두 heldout row를 제외하고, loss는 `CE_dense + 0.25*CE_address`다. 추론 joint는:

```text
known row logits   = dense logits
unseen ㅋ row logits = address logits + beta
other heldout rows = -inf
```

heldout ㅋ 문자를 빈도 교차로 calibration/test로 완전 분리한다. beta는 사전고정
11점 grid에서 calibration 문자로 팔별 하나를 고정한다. test target은 선택에 없다.

TRUE/TOKEN/빈도대 SHUFFLE는 동일 dense head·body·address head·초기값·파라미터다.

## 사망 게이트

```text
TRUE test BPC <= log2(active_vocab)-0.25
final TRUE-TOKEN >= 0.50 BPC, paired CI lower > 0
final TRUE-SHUFFLE >= 0.50 BPC, paired CI lower > 0
step0 차감 learned ownership도 각각 >= 0.50, CI lower > 0
known-target dense BPC가 최선 control보다 0.05 이상 나쁘지 않음
```

1배 1시드 통과 때만 3시드·4배로 간다. 외부 pretrained model·weight·embedding·teacher는 없다.
