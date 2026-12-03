# GLIM4-P 연속탐색 Cycle 153 — 형태소·자모 granularity와 유한표본 regret 장벽

작성일: 2026-08-30  
판정: `NEW_EVALUATION_CRITERION__FINITE_SAMPLE_REGRET_NOT_INFORMATION_GAIN__NO_READY_CANDIDATE`

## 중복 차단

생산적 어간 모음과 `-아/-어`는 새 후보가 아니다. Cycle86은 local·boundary-supervised로 판정했고,
Cycle98은 세종 구어 `21,796 / 805,652 = 2.7054%`라는 낙관 word-token 상한으로 5% gate를 닫았다.
형태음운 rewrite와 morphology normalizer도 Cycle25/74에서 GLIM-C 또는 ledger로 봉인됐다.

## 새 문헌이 고정한 granularity

자모 decomposition은 저자원·제한어휘에서 parameter sharing을 준다. 그러나 2026의 한국어 morpheme-based
tokenization은 빈도 기반 segmentation 대신 형태소 단위를 써서 대체로 성능을 높이고 입력 token 수도
줄였다고 보고했다. 다만 원문은 MoA와 MoB 모두 외부 형태소 분석기 `MeCab-ko`를 사용하고, 학습 몸통도
41M BERT-medium이다. 즉 이 결과는 형태소 granularity의 유용성은 지지하지만 raw 문자에서 GLIM 비트가
형태소·관계를 스스로 출생시킨 증거는 아니다. 일반 GLIM-P의 natural symbol-birth 근거로 승격하지 않는다.

근거:
- https://aclanthology.org/2025.loresmt-1.8/
- https://aclanthology.org/2026.eacl-short.22/

2025 Sino-Korean 연구에서는 같은 Hangul 음절이 같은 형태소를 나타내는 real neighbor와 표면만 같은 fake
neighbor의 차이가 주로 단어 빈도로 설명됐다. 표면형 공유를 semantic law로 자동 승격하면 안 된다.

근거: https://aclanthology.org/2025.findings-emnlp.569/

## 정보량 주장의 정정

full character identity `X`와 가역 GLIM code `phi(X)`는 같은 정보를 가진다. 따라서 unrestricted infinite-data
predictor에서

```text
H(Y | history, X) = H(Y | history, phi(X))
```

이고 canonical code가 새 semantic information을 추가한다고 말하면 틀리다. GLIM 고유 이득이 가능한 곳은
제한된 데이터·parameter·search에서 proper-part sharing이 estimation regret를 줄이는 경우뿐이다.

## 교정된 자연법칙 통계

proper-part grouping `G(X)`가 실제로 유용하려면 단순 mutual information이 아니라 다음 held-out regret를
controls보다 줄여야 한다.

```text
D_TRUE = E_X KL[p(Y_far | X,H) || p(Y_far | G_TRUE(X),H)]
D_CTRL = E_X KL[p(Y_far | X,H) || p(Y_far | G_CTRL(X),H)]

required:
  D_CTRL - D_TRUE >= 0.03 BPC
  covered far legal-choice mass >= 5%
  same group count, support, learner/search bits, data order
```

`G_CTRL`은 codeword length·frequency·group-size multiset을 맞춘 SHUFFLE/TOKEN이다. `Y_far`는 local GLIM-C가
이미 설명한 선택을 뺀 residual이어야 한다. rare/unseen type split을 별도 보고하되 full-LM 증거로 합치지
않는다.

## 왜 이 기준이 알고리즘보다 먼저인가

이 부등식이 실패하면 GLIM prefix tree, clause, HBR block, Bayesian shrinkage 중 무엇을 붙여도 canonical
grouping이 줄일 residual이 없다. 성공하면 그때 최소 hierarchical Write/Read 대수를 만들 수 있다.
즉 state 이름을 먼저 고르는 순서를 뒤집는다.

## 근본·형식·공학 카드

```text
근본:
  legal code와 proper-part sharing만 GLIM이 제공한다. semantic identity는 제공하지 않는다.

형식:
  full-code 정보량은 TOKEN과 동일하고 finite-sample regret만 달라질 수 있다.

공학:
  grouping law가 양성이면 word row를 partial circuit로 줄일 가능성이 있다.
  음성이면 trie/table를 늘리는 것은 장부 재탕이다.

generic 부분:
  morpheme segmentation, hierarchical smoothing, KL/MDL estimation.

GLIM 고유분:
  matched grouping보다 작은 far-residual regret만 인정한다.
```

## 실행 판정

```text
READY_FOR_APPROVAL = NO
CODE = NOT_WRITTEN
CPU_RUN = NOT_RUN
GPU_RUN = NOT_RUN
MORPHEME_GAIN = SUPPLIED_BY_EXTERNAL_ANALYZER_NOT_RAW_GLIM
NEXT = EXTERNAL_ANALYZER_FREE_NATURAL_REGRET_OR_RAW_SYMBOL_BIRTH_EVIDENCE
```

이 기준은 새 벤치마크를 목표로 바꾼 것이 아니라 Cycle150의 유한표본 소유권을 계산 가능한 식으로 만든 것이다.
