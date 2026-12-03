# GLIM4-P 연속 이론탐색 12차 — 기억표현 삼분법

작성일: 2026-08-29  
상태: `NO_FOURTH_MEMORY_MEDIUM__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_12
```

## 정리

물리적으로 유한 정밀도인 causal predictor가 시점 `t` 뒤 보존하는 정보는 다음 셋 중 하나다.

1. `B` bit 이하의 고정상태.
2. 문맥 길이와 함께 실제 저장 bit가 증가하는 작업기억.
3. 고정 개수 셀의 정밀도를 문맥과 함께 증가시키는 상태.

3은 셀 값을 물리적으로 저장하는 bit 수를 세면 2와 같다. 따라서 실제 계산에서는

```text
bounded finite state  OR  context-growing memory
```

밖의 네 번째 기억매질은 없다. 확률, 위상, 실수, spike time에 정보를 숨겨도 정밀도를
비용에서 빼면 안 된다.

## 각 경우의 환원

### 고정상태

`B` bit 상태와 유한 parser state는 최대 `2^B` 상태의 finite-state transducer다. latch,
Boolean circuit, RNN, SNN, reservoir, BDD transition circuit는 전이표의 인수분해가 다를 뿐이다.

새로움은 상태 이름이 아니라 다음 둘 중 하나에서만 가능하다.

- 같은 자연 예측동치함수를 더 작은 회로로 표현한다.
- 같은 회로예산에서 더 좋은 동치류를 학습한다.

그러나 ICLR 2026 결과는 positive examples에 prefix별 next-symbol support까지 주어도 bounded
DFA의 PAC 학습이 일반적으로 computationally hard하며, 효율적 학습에는 membership query와
LM teacher가 필요함을 보였다. 외부 teacher 없이 next-loss만으로 정확 quotient를 자동 발견하면
된다는 가정은 근거가 없다.

근거: https://proceedings.iclr.cc/paper_files/paper/2026/hash/c541db4fb9e391c377c44e1cebeebe56-Abstract-Conference.html

### 문맥 작업기억

raw tape, stack, pointer, KV, proof graph, named register, sparse slot은 모두 이 경우다. 이는
임의 관계의 식별성을 보존할 수 있지만 저장량 하한을 없애지 않는다. 새 후보가 되려면
저장매질 이름이 아니라 `어떤 사건을 쓰고 어떤 query가 읽는지`를 next-loss에서 공동으로
학습하는 새 인과법이 필요하다.

### 고정상태 함수의 회로 컴파일

ROBDD/MTBDD는 동일 cofactor subgraph를 정확히 합치며 주어진 변수순서에서 canonical하다.
하지만 최악 크기는 지수이고, 예측함수의 shared cofactors가 실제로 많을 때만 줄어든다.

근거: https://www.cs.tufts.edu/~nr/cs257/archive/randall-bryant/bdds.pdf

## BDD/결정회로 후보의 사전 기각

GLIM4-01의 `f(last64)`를 MTBDD로 컴파일하는 생각은 새 상태가 아니라 LCC row의 exact
회로압축이다. 이것을 다시 실험하지 않는 이유는 다음 직접증거가 이미 있기 때문이다.

- key-disjoint LPCO에서 static `f(last64)`의 forest/parity/shared-rule 대체가 닫혔다.
- program-logit oracle에서 TRUE canonical 압축은 SHUFFLE보다 `0.058987 BPC` 나빴다.
- reusable canonical unique law mass는 `0.002122 choice-BPC`뿐이었다.
- exact 100M context-key 집합만의 정보하한도 `197.70 MiB`였다.

ROBDD가 low-order forest보다 더 일반적인 것은 맞지만, 동일 cofactor가 많다는 양성 증거가
전혀 없고 최악 지수비용까지 있다. 따라서 현재 실행하면 성공원인 기반 가설이 아니라
`작은 회로가 우연히 있기를 바라는` 실험이다.

판정: `BLOCKED_NO_POSITIVE_CAUSE__DO_NOT_RUN_BDD`.

## 남은 연구문

고정상태에서 새 물질을 찾는 방향은 끝났다. 다음 이론탐색은 문맥 작업기억을 허용하되,
기존 fixed similarity pointer와 CBPD proof rule이 아닌 다음 한 줄을 요구한다.

```text
동일한 학습 객체가 Write condition, inverse Read condition, delayed Credit를 함께 소유하고,
그 객체가 raw GLIM literal을 직접 조작하며 TOKEN/SHUFFLE보다 짧아지는 이유가 있어야 한다.
```

이 조건을 만족하는 실제 계산법이 나오기 전에는 코드·학습·GPU를 열지 않는다.

