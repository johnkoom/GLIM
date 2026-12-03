# GLIM3-653 RRDC 사전설계

## 발명 질문

649의 58-bit 전문가는 ㅋ unseen target에 강했고, 652의 C/J/T 전문가는 일반 unseen
target에 강했다. 후보 row 자체의 초성 family로 전문가를 고정하면 두 신호를 동시에
joint output으로 만들 수 있는가?

## Row-routed dual composer

```text
known row       = dense logits
unseen cho=ㅋ    = 58-bit address score + beta_address
other unseen row = log p(C)+log p(J)+log p(T) + beta_component
```

train loss는 `CE_dense + 0.125*CE_address + 0.125*(CE_C+CE_J+CE_T)`다. 두 beta는
generic/ㅋ가 모두 든 calibration 문자에서 동시에 고르고 test 문자는 겹치지 않는다.
target을 본 뒤 expert를 고르는 게 아니라 후보 row의 고정 초성으로 라우팅한다.

TRUE·TOKEN·빈도대 SHUFFLE는 같은 두 head·body·초기값·parameter를 쓴다.

## 사망 게이트

```text
combined TRUE BPC <= log2(active_vocab)-0.25
combined final 및 step0차감 TRUE-control >= 0.50, CI lower > 0
generic와 ㅋ 각각 final TRUE-control >= 0.50, CI lower > 0
known dense BPC 보존
```

1배 1시드 통과 때만 3시드·4배. 외부 pretrained model·weight·embedding·teacher는 없다.
