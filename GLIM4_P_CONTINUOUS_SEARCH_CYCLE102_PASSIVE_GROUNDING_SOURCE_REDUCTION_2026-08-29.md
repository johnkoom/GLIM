# GLIM4-P 연속탐색 Cycle 102 — passive raw sequence grounding의 정보원 환원

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `PASSIVE_NEXT_LOSS_CANNOT_BY_ITSELF_SELECT_A_NONPREDICTIVE_SEMANTIC_GROUNDING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 전제

학습기가 받는 것은 raw GLIM sequence `X`, 고정된 가역 GLIM-C 연산, 다음 합법 branch의
log-loss뿐이다. annotation, 외부 parser, action/intervention, latent label은 없다.

후보 abstraction certificate `p=(E_p,D_p,H_p,w_p)`를 선택하는 관측근거는 다음 네 정보원으로
분해된다.

```text
I.   code form만의 성질                   -> canonical surface/compiler law
II.  occurrence equality·frequency·position -> index/cache/ledger
III. future continuation 차이              -> predictive quotient 또는 그 압축모형
IV.  외부 label·schema·intervention         -> supplied grounding
```

이는 모든 계산문법의 분류가 아니라, 현재 허용된 입력에서 certificate를 다른 certificate보다
선호하게 만드는 **증거의 공급원** 분류다.

## 환원

### I. code form

초중종·proper-part·legal branch·bit depth만으로 선택한 `E_p,D_p`는 GLIM-C가 제공하는
orthographic/morphological abstraction이다. GLIM 고유일 수 있지만 corpus meaning과 무관하며
고정 alphabet에서는 TOKEN 회로가 fixed compiler overhead로 모사한다.

### II. occurrence 통계

동일 span, 반복위치, 동시출현, 빈도를 쓰면 다른 기호와의 실제 관계 row를 보존해야 한다.
exact하면 context-growing ledger이고, hash/sketch하면 collision 또는 point-query 정보손실이 생긴다.

### III. future prediction

서로 다른 history를 continuation behavior로 합치면 정의상 predictive equivalence다. table이면
causal-state/PDFA ledger, 고정 latent면 finite quotient, 수치 factor면 vector/SSM, clause로 줄이면
grammar·logic·program induction이다. RAPI certificate는 마지막 갈래의 명시형이지만 새 정보원은 아니다.

### IV. auxiliary supervision

진짜 intervention, task label, known primitive behavior, ontology가 있으면 behavioral abstraction을
발명할 수 있다. Cycle101 문헌의 성공원인이다. 그러나 현재 natural passive LM 조건에는 없다.

## GLIM self-intervention 반례

GLIM proper-part의 합법 대체를 스스로 생성해 behavioral equivalence를 재는 아이디어도 새 정보원을
만들지 않는다.

```text
mutation을 code validity/reconstruction으로 채점 -> I
관측 corpus의 후속확률로 채점             -> II 또는 III
관측되지 않은 mutation의 정답효과를 가정    -> IV를 몰래 공급
```

즉 branch mutation은 유용한 augmentation/검증수단일 수 있으나, 결과를 판정할 독립 환경이 없으면
semantic intervention이 아니다. Cycle28의 counterfactual Credit과 Cycle89의 observational causal
state를 다른 이름으로 다시 열 수 없다.

## RAPI에 대한 정확한 수정

RAPI의 `E/D -> H -> NextChoice` topology는 완전하다. 부족한 것은 칸이 아니라 `E/D`를 자연
semantic unit으로 고르는 독립 정보다.

따라서 다음 둘 중 하나가 추가로 입증돼야 한다.

```text
A. canonical GLIM form 자체가 자연 nonlocal relation law를 TOKEN보다 짧게 만든다.
B. passive next-loss 밖의 자가지도 관측량이 있으며, 외부 schema가 아니면서 GLIM-C에서 계산된다.
```

A는 기존 matched 자연증거가 최대 약 `+0.012 BPC` 또는 reusable law `+0.002122 choice-BPC`라
관문에 못 미친다. B는 아직 발견되지 않았다.

## 판정

```text
맞음:
  현재 연구는 메모리 형태가 아니라 semantic grounding의 정보원까지 좁혔다.
  RAPI의 구조적 깊이는 이전 단일 state 튜닝과 다르다.

틀림:
  GLIM legal mutation을 만들 수 있다는 사실만으로 진짜 의미개입이 생긴다.
  next-loss가 abstraction, relation, inverse query를 서로 독립적으로 감독한다.

미확인:
  GLIM-C에서 계산되는 제5의 자가지도 관측량이 존재한다.
```

최종 상태는
`PASSIVE_NEXT_LOSS_CANNOT_BY_ITSELF_SELECT_A_NONPREDICTIVE_SEMANTIC_GROUNDING`.

코드·학습·GPU는 열지 않는다. 다음 탐색은 B의 후보를 무작정 만들지 않고, 자연언어가 raw
sequence 안에서 스스로 제공하는 verification signal이 있는지로 한정한다.

## 계보

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE28_COUNTERFACTUAL_OWNERSHIP_TRAINING_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE40_ADDRESS_BIRTH_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE56_FIXED_ALPHABET_CIRCUIT_SIMULATION_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE89_DISCRETE_CAUSAL_ABSTRACTION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE101_RAW_SYMBOL_ABSTRACTION_SOURCE_TRILEMMA_2026-08-29.md`
