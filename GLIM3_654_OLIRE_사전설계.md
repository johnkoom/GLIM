# GLIM3-654 OLIRE 사전설계

## 발명 질문

653의 실패가 전문가 신호 자체의 모순이 아니라, 두 원본을 한 body와 바뀐 손실비로
재학습하면서 생긴 파괴라면, 이미 검증된 649·652를 독립 보존한 row 합성은 살아야 한다.

## Original-Loss Independent Row Experts

```text
address expert   = 649 AddressLM, CE weight 1.0, 독립 body
component expert = 652 ComponentHybridLM, dense + 0.25*CJT, 독립 body

known row         = component expert dense logits
unseen cho=ㅋ     = address expert GLIM58 score + beta_address
other unseen row = component expert C/J/T product + beta_component
```

두 expert는 같은 batch schedule로 학습하지만 parameter·optimizer·gradient를 공유하지
않는다. TRUE·TOKEN·빈도대 SHUFFLE는 같은 두 body, 파라미터 수, 초기값을 가진다.
cal/test 문자는 분리하고 두 beta는 combined cal에서만 동시에 고른다.

## 사망 게이트

```text
combined TRUE BPC <= log2(active_vocab)-0.25
combined final 및 step0차감 TRUE-control >= 0.50, CI lower > 0
generic와 ㅋ 각각 final TRUE-control >= 0.50, CI lower > 0
known dense BPC 보존, 누출 0, finite, parameter identity
```

1배 1시드 통과 때만 3시드·4배. 실패하면 649+652 출력결합 계열을 닫는다.
외부 pretrained model·weight·embedding·teacher는 없다.
