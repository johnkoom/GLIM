# GLIM4-P 연속 이론탐색 26차 — whole-sequence Boolean energy 환원

작성일: 2026-08-29  
상태: `CYCLE_26_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_26
```

## 후보

causal recurrence 대신 전체 GLIM literal sequence 위의 translation-invariant Boolean
energy/constraint program을 학습한다. 추론 때 prefix와 후보 legal bit를 고정하고 에너지 또는
증명수를 비교한다.

- State: raw GLIM prefix와 고정 clause/rule program
- Write: prefix tape에 관측 literal append
- Compose: 겹치는 clause factor의 conjunction/sum
- Read: 후보 bit를 clamp한 conditional energy
- Credit: pseudo-likelihood/contrastive next-bit loss
- LegalOutput: GLIM-C branch만 clamp 가능

## 환원

1. clause의 시간반경이 bounded면 finite-order Markov/Boolean law/context model이다.
2. 임의 거리 변수와 position relation을 허용하면 매 prediction마다 raw tape를 검색하는
   symbolic attention/pointer가 된다.
3. event마다 latent variable/factor를 만들면 context 길이만큼 factor graph가 자라는 장부다.
4. rule 변수를 가진 작은 program은 가능하지만 raw text에서 rule을 찾는 과정은 ILP/program
   synthesis/anti-unification이다.
5. energy를 dense neural circuit로 근사하면 GLIM literal이 generic hidden representation으로
   넘어간다.

noncausal 학습은 미래를 볼 수 있게 하지만, causal test 시점의 binding state를 공짜로 만들지
않는다. 후보가 강해지려면 결국 과거 선택, growing latent graph, 또는 learned dense state 중
하나가 필요하다.

## 과거 계보

- reusable Boolean relation law와 clause learner
- factor graph/probabilistic circuit/RPC
- two-sided substitution과 anti-unification
- pointer/cache/ledger 계열

## 판정

`BLOCKED_REPEAT__GLOBAL_ENERGY_MOVES_COST_TO_TAPE_SEARCH_OR_FACTOR_GRAPH`

Glauber step 수, clause width, SAT solver, pseudo-likelihood 설정을 바꾸는 것은 새 상태축이 아니다.
