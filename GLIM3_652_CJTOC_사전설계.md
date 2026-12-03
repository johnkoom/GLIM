# GLIM3-652 CJTOC 사전설계

## 발명 질문

649–650의 58-bit Hamming output은 generic OOV를 조립하지 못했다. 이미 645에서
소유권이 컸던 초·중·종 categorical 확률을 unseen row 생성에 직접 쓰면 되는가?

## 알고리즘

dense known head와 20/22/29 component heads를 함께 학습한다.

```text
loss = CE_dense + 0.25*(CE_C + CE_J + CE_T)
known logits = dense logits
unseen logits(y) = log p(C_y)+log p(J_y)+log p(T_y)+beta
```

heldout 일반/ㅋ 문자를 각각 빈도 교차로 cal/test 분리하고 합친 cal에서 beta 하나를
고정한다. TRUE·TOKEN unique random triple·빈도대 SHUFFLE는 같은 head/초기값/parameter다.

## 사망 게이트

1배 1시드에서:

```text
combined unseen TRUE BPC <= log2(active_vocab)-0.25
combined final/step0차감 TRUE-control 각각 >= 0.50, CI lower > 0
generic와 ㅋ 각각 final TRUE-control >= 0.25, CI lower > 0
known dense BPC가 최선 control보다 0.05 이상 나쁘지 않음
```

통과 때만 3시드·4배. 645의 shortlist가 아니라 실제 joint output row 확장이다.
외부 pretrained model·weight·embedding·teacher는 없다.
