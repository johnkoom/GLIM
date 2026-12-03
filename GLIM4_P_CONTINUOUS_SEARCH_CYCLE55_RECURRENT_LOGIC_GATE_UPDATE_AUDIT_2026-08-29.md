# GLIM4-P 연속 이론탐색 55차 — 순환 논리게이트 최신판 감사

작성일: 2026-08-29  
상태: `BLOCKED_REPEAT__LEARNABLE_BOOLEAN_RECURRENCE_IS_NOT_RELATIONAL_BINDING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_55
```

## 조사 대상

- Recurrent Deep Differentiable Logic Gate Networks, 2025.
- Recurrent Differentiable Ternary Logic Gate Network, 2026.
- Differentiable Logic Cellular Automata, 2025.

## 실제로 새로 확인된 것

1. relaxed truth-table gate를 학습한 뒤 hard Boolean circuit로 굳히는 순환모델은 실제
   seq2seq 학습이 가능하다.
2. ternary `{false, unknown, true}` gate는 정보가 사라질 때 틀린 값으로 뒤집히지 않고
   `unknown`으로 퇴행하는 구조보장을 줄 수 있다.
3. 주어진 STL 공식처럼 목표의 시간논리가 이미 알려지면 공식 구조에서 필요한 hidden
   state 하한을 산출할 수 있다.

이는 `Boolean recurrence는 학습 자체가 불가능하다`는 주장만 반박한다.

## GLIM 병목 대입

RDDLGN은 token embedding을 먼저 쓰고 고정 binary hidden을 순환시킨다. R-DTLGN은 외부에서
주어진 predicate와 STL 공식을 사용한다. 자연 GLIM 흐름에는 그 predicate, relation role,
query formula가 주어지지 않는다.

```text
State:       bounded Boolean/ternary recurrent cells
Write:       shared gate update; address-value 분리 없음
Compose:     recurrence unroll; 구간 합성 불변량 없음
Read:        fixed output gates; content query 선택 없음
Credit:      relaxed gate gradient는 존재
LegalOutput: GLIM-C를 붙이면 가능
```

학습 가능한 gate는 `Credit`을 개선하지만 빠진 `Write(address,value)`와 `Read(query,state)`를
만들지 않는다.

## 기존 직접 반증과의 일치

- recurrent bit lattice 100K는 TRUE가 TOKEN보다 `+0.931693 BPC` 좋았지만 기존 sequential
  joint보다 `0.295641 BPC` 나빴다.
- field convolution은 TRUE `7.438887`, exact bigram `5.482390 BPC`로 lexical prediction을
  회수하지 못했다.
- 논리직물 무실행감사는 RDDLGN이 긴 sequence, hard collapse, GLIM 고유분, RTX 공학경로를
  해결하지 못함을 이미 봉인했다.

## ternary unknown을 관계기억에 쓰는 반례

주소 `a,b`에 서로 다른 값을 쓸 때 고정 cell 하나가 두 주소를 합치면

```text
true/false 중 하나를 보존 -> 다른 relation에서 false positive
unknown으로 퇴행       -> 두 relation 모두 선택 recall 소실
```

이다. 주소별 cell을 늘리면 register/ledger, hash cell을 쓰면 collision sketch다. ternary
안전성은 오류형태를 개선하지만 관계용량 하한을 없애지 않는다.

## 판정

```text
A in cycle52:
  learnable hard Boolean recurrence = FEASIBLE
  new nonledger relational state    = NOT FOUND
  canonical GLIM large natural law  = NOT FOUND
```

gate 수, lattice 폭, ternary/Boolean 선택, surrogate, 반복 깊이를 바꾼 실험은 열지 않는다.
이 후보는 22차 cellular Boolean dynamics와 2026-08-24 논리직물 판정의 같은 상태대수다.

## 다음 증거원

Boolean 회로 재료를 더 바꾸지 않는다. 다음 탐색은 neural-free 또는 symbolic predictor 중
Transformer와 실제 자연 LM을 비교한 최신 사례를 찾아, 성공이 `장부`가 아닌 학습 가능한
재사용 법칙에서 나왔는지 역으로 추출한다.

## 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE22_CELLULAR_BOOLEAN_DYNAMICS_REDUCTION_2026-08-29.md`
- `GLIM_초고성능_후보_논리직물_무실행판정_2026-08-24.md`
- `GLIM4_01_종합판정.md`
