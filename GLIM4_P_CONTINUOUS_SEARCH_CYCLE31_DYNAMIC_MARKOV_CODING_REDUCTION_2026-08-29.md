# GLIM4-P 연속 이론탐색 31차 — Dynamic Markov Coding 환원

작성일: 2026-08-29  
상태: `CYCLE_31_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_31
```

## 성공원인 기반 후보

GLIM4-01의 bit-context 예측은 보존하되, 자주 쓰인 전이의 도착상태를 복제해 필요한 문맥만
분리하면 고정 order64 장부보다 작은 동적 bit automaton이 될 수 있다는 가설이었다.

```text
State:       bit 전이확률을 가진 cloned finite-state graph
Write:       관측 전이 count 증가와 조건부 state clone
Compose:     전이함수 합성
Read:        현재 state의 0/1 posterior
Credit:      online code length
LegalOutput: GLIM-C legal branch mask
```

## 이론 즉사

- DMC는 binary message를 한 번 순회하며 state cloning으로 적응하는 실제 bit predictor다.
  https://cs.uwaterloo.ca/research/tr/1986/CS-86-18.pdf
- 그러나 Bell·Moffat의 분석은 원형 DMC가 만드는 automata가 모두 finite-context automata이며
  variable-order Markov model보다 표현력이 크지 않음을 보였다.
  https://academic.oup.com/comjnl/article-abstract/32/1/16/341885
- state merging을 붙여도 유사 문맥을 합치는 predictive quotient가 되고, clone을 계속하면
  memory가 차기까지 state가 증가하는 context ledger다.

저장소의 CTW/context mixer, predictive quotient, bit automaton 실패계보와 상태대수가 같다.
GLIM grammar 초기 braid만 바꿔도 GLIM-C local prior일 뿐 장거리 `Write/Read`가 생기지 않는다.

## 판정

`BLOCKED_REPEAT__DMC_IS_FINITE_CONTEXT_AUTOMATON`

상태복제 임계값·초기 braid·merge 기준을 튜닝하는 실험은 금지한다.
