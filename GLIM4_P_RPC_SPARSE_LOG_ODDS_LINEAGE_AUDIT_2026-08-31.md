# GLIM4-P/RPC sparse log-odds Read 문헌 계보 감사

날짜: 2026-08-31  
판정: `NOT_NEW_MATH__VALID_COMPONENT_CANDIDATE__GLIM_COMPOSITION_UNVERIFIED`

## 확인한 원문

Kenneth Heafield, Chase Geigle, Sean Massung, Lane Schwartz,
"Normalized Log-Linear Interpolation of Backoff Language Models is Efficient", ACL 2016.

- 논문: https://aclanthology.org/P16-1083/
- PDF: https://aclanthology.org/P16-1083.pdf

Brian Roark, Alexander Gutkin,
"Design principles of an open-source language modeling microservice package for AAC text-entry applications", SLPAT 2022.

- 논문: https://aclanthology.org/2022.slpat-1.1/
- PDF: https://aclanthology.org/2022.slpat-1.1.pdf

Ryan Cotterell, Sabrina J. Mielke, Jason Eisner, Brian Roark,
"Are All Languages Equally Hard to Language-Model?", NAACL 2018.

- 논문: https://aclanthology.org/N18-2085/

Austin Matthews, Graham Neubig, Chris Dyer,
"Using Morphological Knowledge in Open-Vocabulary Neural Language Models", NAACL 2018.

- 논문: https://aclanthology.org/N18-1130/

## 겹치는 핵심

논문은 여러 backoff LM의 확률을 지수 가중 곱한 뒤 정확히 정규화한다.

```text
p(y|h) proportional to product_i p_i(y|h)^lambda_i
```

또한 어떤 component에서든 현재 context에 명시적으로 나타난 target들의 합집합을 만들고, 그 밖의 대부분 target은
lower-order backoff 질량으로 한 번에 계산한다. 즉 GLIM 후보의 다음 두 주장 모두 선행기술 범위다.

1. d1·d2 conditional을 unigram 대비 log-ratio product로 결합한다.
2. explicit target union과 background mass만으로 full-vocabulary 합을 정확히 계산한다.

GLIM 식은 Dirichlet-unigram smoothing 때문에 합집합 밖 ratio가 상수라는 더 단순한 특수형이다.

## 남는 차이와 정확한 주장 경계

| 요소 | 판정 |
|---|---|
| log-linear/product Read | 기존 방법 |
| sparse union exact normalization | 기존 방법의 특수형 |
| scalar `a,b`의 concave calibration | 일반 log-linear 학습 |
| bit/문자 prefix의 단일 lexicographic interval | 일반 정렬 성질 |
| 누적합 차이로 word mass를 character-prefix mass로 내림 | 기존 구현 방법 |
| GLIM bit path를 문자 내부 C/J/T까지 연장 | GLIM 적용점, 우위 미확인 |
| whole-word/character/OOV 생성 mixture | 기존 open-vocabulary LM 계열 |
| GLIM raw-character known-word/ESC legal execution | GLIM 적용점, 정확성은 toy 미검증 |

따라서 `새 수학적 예측 알고리즘`, `새 sparse normalization`, `새 word-to-character prefix Read`,
`새 word/character open-vocabulary mixture`라고 쓰면 모두 틀리다. 주장 가능한 것은 `알려진 희소 확률 결합,
lexicographic prefix Read, open-vocabulary mixture를 canonical 한글 bit-program의 실행경로에 조립한 비벡터
GLIM 기준선 후보`까지다. 이 조립의 논문·특허 신규성도 별도 선행기술 조사 전에는 미확인이다.

## 후보를 폐기하지 않는 이유

이번 감사는 신규성 판정이지 성능 반증이 아니다. 기존 1M 재감사에서 d1 exact+unigram은 unigram보다
`+0.081087 BPC`였고, exact joint2는 저장·coverage가 나빴다. 알려진 log-linear 결합은 그 양성 d1을 유지하면서
d2를 새 joint row 없이 시험하는 통제된 Read다.

반대로 이 문헌 때문에 `background exact normalization` 자체를 발명 성과로 세거나, 그 사실만으로 GLIM이
Transformer보다 효율적이라고 추론하는 것은 금지한다.

## 다음 gate

순서는 바뀌지 않는다.

1. raw-character adapter toy에서 확률합·OOV·구분자·legal output을 전수 검증.
2. 통과 뒤 1M에서 arithmetic d1 baseline과 log-linear d1/d2를 동일 장부로 비교.
3. 품질 이득이 있어도 canonical GLIM prefix Read의 시간·scratch·저장비용을 별도 측정.
4. `TOKEN_LEX`와 맞춘 `ARBITRARY_BINARY_TREE` 통제로 이득이 GLIM C/J/T 구조 때문인지 일반 prefix index
   또는 임의 bit tree 때문인지 분리.

현재 코드·CPU·GPU 실행은 0회다.
