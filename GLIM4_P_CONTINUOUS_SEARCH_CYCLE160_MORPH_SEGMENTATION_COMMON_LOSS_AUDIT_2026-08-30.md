# GLIM4-P 연속탐색 Cycle 160 — 형태 분해의 공통 손실·무작위 대조 감사

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__MORPH_PPL_POSITIVES_FAIL_COMMON_UNIT_OR_REDUCE_TO_STATIC_SUFFIX_CLASS`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE
```

## 검색 질문

자연어의 언어학적 분해가 vocabulary·모델 크기만이 아니라 예측 대상까지 맞춘 무작위/통계적 분해보다
공통 base-unit loss를 낮추는가?

## 문헌 판정

### Müller & Schütze 2012

21개 유럽 언어에서 morphology/shape class를 Kneser–Ney word LM과 보간해 word perplexity를
`3~11%` 줄였다. 그러나 저자 분석상 정교한 형태분석보다 **빈도순 word-final suffix 식별**만으로 거의
모든 이득이 났고, suffix 개수·분해법보다 rare-word frequency threshold가 더 중요했다.

상태는 `g(word)` class transition과 class 안 word emission을 저장하는 class n-gram이다. 이는
GLIM4-P Cycle86/90의 local form-row quotient 및 F1 static-form class와 동형이며, 비국소 address/value
binding이나 query 선택 읽기가 아니다.

근거: <https://aclanthology.org/N12-1043/>

### Hou et al. 2023

Finnish/Russian/English/Turkish에서 BPE와 Morfessor/StateMorph의 vocabulary 크기를 맞추고 GPT/BERT를
학습했으며 morphology segmentation의 token perplexity가 대체로 낮았다. 하지만 segmentation마다 token
열과 token당 원문 문자 수가 달라 공통 확률사건이 아니다. 논문은 BPB/BPC나 원문 문자열 likelihood를
보고하지 않았고 sentence-level LM에 한정했다. 따라서 표의 PPL 차이를 GLIM의 bit/character BPC
이득으로 환산할 수 없다.

근거: <https://aclanthology.org/2023.emnlp-main.459/>

### Álvarez Mellado 2025

Spanish morphology-aware Transformer는 LAMBADA final-word accuracy `0.400` 대 vanilla `0.338`, agreement
`0.926` 대 `0.864`로 높았다. 그러나 공통 단위 BPB의 각 family 최선은 vanilla `0.657`, morph-aware
`0.781`로 vanilla가 더 낮았다. 모델은 dense Transformer이고 masking/tokenization도 달라 GLIM 고유
State 증거가 아니다.

근거: <https://aclanthology.org/2025.emnlp-main.1552/>

## 여섯 메커니즘 환원

| 항목 | 실제 연산 | 판정 |
|---|---|---|
| State | word/suffix class n-gram 또는 Transformer hidden | static table / generic vector |
| Write | class counts 또는 gradient | address/value 자생 없음 |
| Compose | n-gram concat 또는 Transformer | GLIM 합성 불변량 없음 |
| Read | class lookup 또는 attention | suffix lookup / vector selector |
| Credit | token PPL, BPB, task loss | common loss에서 GLIM 양성 없음 |
| LegalOutput | token softmax | GLIM legal joint output 아님 |

## 새로 잠그는 측정 관문

서로 다른 segmentation의 token PPL은 공통 결과공간 손실이 아니므로 앞으로 GLIM-P 양성으로 세지 않는다.
비교는 동일 원문에 대한 `bits/byte`, `bits/character` 또는 GLIM legal leaf 전체의 exact arithmetic-code
length로 해야 한다. word accuracy·agreement·downstream 점수도 이 값을 대신하지 못한다.

## 실패사 환원

- 빈도 suffix class: Cycle74/86/90의 형태·local quotient.
- StateMorph/Morfessor: latent segmentation + finite-state/table ledger.
- Transformer morphology-aware: Cycle153/159의 vector preprocessing.
- token PPL: 단위가 다른 수치를 BPC로 확대하는 metric substitution.

따라서 새 CPU 후보는 없다. 다음 이론 감사는 segmentation을 바꾸는 연구가 아니라, **원문 symbol을
전단사 치환해 빈도·길이·token boundary를 완전히 보존한 orthography permutation intervention**에서
canonical structure만의 유한표본 이득을 측정한 1차 문헌으로 이동한다.
