# GLIM 초고성능 후보 — GACTM 알고리즘 설계

상태: `ALGORITHM_ONLY_NO_MODEL_NO_GPU`  
이름: **GLIM Automaton Context-Tree Machine**

## 발명 문장

GLIM code를 raw bitstring이나 11,185개 leaf로 보지 않는다. 합법 실행어 전체를 같은
오른쪽 언어를 가진 prefix끼리 몫낸 최소 acyclic automaton으로 컴파일하고, 문법상
선택이 필요한 branch만 시간 예측사건으로 만든다. 강제 bit는 계산하지 않는다.

```text
raw GLIM trie                 77,253 nodes
minimal right-language DAG       240 states       321.8875x 축약
binary-choice states               59
forced states                     180
terminal states                     1
평균 code 길이                 38.0543 bits/char
평균 실제 선택                 16.9695 choices/char
강제 bit 제거                      2.2425x
full legal softmax/선택비       11,185/16.9695 = 659.1x
현재 1,817 vocab/선택비         1,817/16.9695 = 107.1x
```

이 수치는 문법 topology와 후보 scoring의 정확한 비다. Transformer 몸통 전체가 100배
빨라졌다는 주장은 아직 하지 않는다.

## 확률 기계

최소 automaton의 현재 선택상태를 `q`, 선택 bit를 `b`라 한다. 한 글자의 경로에서 강제
edge는 확률 1로 접고, 두 child가 있는 59개 상태에서만 다음을 계산한다.

```text
p(b | q, branch-history)
```

branch-history는 이전 글자들과 현재 글자 prefix에서 실제로 지난 `(q,b)` 사건열이다.
각 `q`는 general finite-context CTW forest를 갖고, 얕은 suffix는 여러 글자의 GLIM
조립규칙을 공유하고 깊은 suffix는 현재 prefix와 exact lexical 문맥을 복원한다. KT
확률과 context-tree weighting으로 깊이를 Bayesian mixture하므로 고정 order 선택과
backoff threshold를 두지 않는다.

문자확률은 실제 branch들의 곱이다.

```text
p(y | history) = product_j p(b_j(y) | q_j(y), prior branch events)
```

automaton이 합법 GLIM 실행어만 받아들이고 모든 강제 edge를 포함하므로 전 leaf 확률합은
구조적으로 1이다. 714처럼 매 글자 77,253노드를 열거하거나 사후 projection하지 않는다.

## 기존 실패와 비동형

- 711: 예측 residual로 문맥사건을 128 leaf에 군집한 learned tree. GACTM은 GLIM 합법
  언어의 정확한 최소 automaton이며 예측 cluster를 만들지 않는다.
- 712/713: fixed order-20/64 raw bits가 불법 경로와 강제 bit까지 예측. GACTM은 branch
  사건만 예측하고 문법 밖 확률질량이 처음부터 0이다.
- 714: raw predictor를 유지한 채 11,185 leaf를 사후 정규화. GACTM은 native normalized
  generator라 전수 후보 계산이 없다.
- 670/674/675: 초·중·종 독립 factor head. GACTM은 전체 prefix-free joint language의
  경로확률이며 독립 BCE를 쓰지 않는다.

CTW 자체는 기존 범용 압축법이다. 새 후보의 소유권은 CTW라는 이름이 아니라
`GLIM 최소문법 몫 automaton + branch-event temporal language + exact joint generation`의
결합과 TRUE/TOKEN/SHUFFLE 인과에서만 인정한다.

## 구현 전·후 관문

정적 compiler가 다음을 모두 증명할 때만 CPU 1M 한 판을 연다.

```text
exact encode/decode, prefix-free, 11,185 legal leaves
minimal states <= 250, choice states <= 64
mean choices/char <= 17.5
every accepted path probability finite, exact normalization error <= 1e-10
step0 TRUE/TOKEN/SHUFFLE probability identity
```

1M/200K 단일 판정은 다음 전부를 요구한다.

```text
SHUFFLE_BPC - TRUE_BPC >= 0.15
TOKEN_BPC   - TRUE_BPC >= 0.15
TOKEN_BIGRAM_BPC - TRUE_BPC >= 0.10
choice evaluations <= 0.01 * 11,185-candidate evaluations
```

통과 전 GPU와 neural body는 금지한다. 통과하면 50M에서 동일 wall/memory의 GLIM136,
xLSTM, causal Transformer와 한 번 비교하고, 그때도 `>=0.10 BPC`와 실제 throughput
격차를 동시에 요구한다. 실패하면 CTW depth·prior·state 수를 튜닝하지 않고 닫는다.
