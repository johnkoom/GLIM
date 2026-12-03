# GLIM3-656 Conditional Triadic Open-Vocabulary Composer 사전설계

## 질문

652의 독립식 `P(C|h)P(J|h)P(T|h)`은 joint 음절분포가 아니다. 알려진 올바른
chain rule `P(C|h)P(J|C,h)P(T|C,J,h)`을 사용하면 generic/ㅋ unseen target을
동시에 조립할 수 있는가.

## 조건부 조립기

```text
h_C  = tanh(W_C h + e_C(C))
h_CJ = tanh(W_J h_C + e_J(J))

log P(C,J,T|h)
  = log P(C|h) + log P(J|C,h) + log P(T|C,J,h)
```

출력은 19×21×28 합법 현대 한글 전체에 대해 정확히 정규화된다. dense known row는
그대로 두고 heldout row에만 조건부 score+calibrated beta를 붙인다. output heads는
0 초기화해 TRUE/TOKEN/SHUFFLE의 step0 joint logits를 exact 동일하게 만든다.

- TRUE: 실제 C/J/T
- TOKEN: 고정 unique random triple token address
- SHUFFLE: 빈도대 보존 C/J/T row shuffle
- 같은 body·head·파라미터·초기값·batch
- cal/test heldout 문자는 분리, heldout raw target은 train에서 UNK

## 사망 게이트

combined TRUE가 uniform보다 0.25 이상 낮고, final 및 step0차감 TRUE-control이
각 `+0.50 BPC`, generic/ㅋ 각각 `+0.25`, paired CI lower > 0, known dense 보존.
1배 1시드 통과 때만 3시드·4배. 실패하면 조건부/독립 C/J/T 출력조립 축을 닫는다.

이 chain rule은 Cognetta et al. (EACL 2023,
`https://aclanthology.org/2023.eacl-main.172/`)의 공개 원리이며 GLIM 고유 발명으로
주장하지 않는다. 외부 code/model/weight/embedding/teacher는 사용하지 않고 로컬로
독립 구현한다.
