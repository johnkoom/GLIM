# GLIM4-P 연속탐색 Cycle 109 — 재주사·factor graph·register 환원

작성일: 2026-08-29  
판정: `NO_NEW_HYPOTHESIS__THREE_NONVECTOR_ESCAPE_ROUTES_REDUCED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 사용자 지시 잠금

```text
목표:
  raw GLIM legal-choice에서 동적 관계의 address/value/query를 학습·보존·선택 읽는 일반 예측기관.

반드시 지킬 것:
  GLIM 문자-비트 lineage, legal mass 1, State/Write/Compose/Read/Credit,
  TRUE/SHUFFLE/TOKEN, 과거 실패 비반복.

하면 안 되는 것:
  vector embedding, pretrained teacher, supplied parser/schema, 실패한 AIA Z-only 수리판.

이번에 허가된 범위:
  이론·문헌·환원 감사만. 코드·학습·GPU는 미허가.
```

## GOAL 카드

```text
활성 GOAL:
  GLIM 구조가 소실되지 않는 GLIM 고유 일반 예측 알고리즘 후보 도출.

미해결 병목:
  raw next-loss만으로 address와 inverse query가 함께 태어나는 Write/Read.

직접 측정값:
  nonlocal BPC, TRUE-SHUFFLE/TOKEN, 합성, physical bytes, 실제 latency.

범위 적합성:
  응용·분류·외부 benchmark가 아니라 같은 next-choice predictor 상태대수만 감사.
```

## 후보 A — query-triggered raw rescan

현재 legal query가 과거 raw GLIM tape를 양방향으로 다시 훑고, 작은 finite transducer가 일치하는 occurrence를 찾아 읽는 방법이다. persistent KV를 없애고 읽기 시간으로 바꿀 수 있다.

```text
State: GLIM-C state + finite scanner control + read-only raw prompt
Write: 별도 write 없음; prompt 자체가 evidence tape
Compose: raw concatenation + boundary state
Read: current query로 two-way scan
Credit: scanner transition/rule의 next-choice loss
LegalOutput: GLIM-C branch normalization
```

### 환원

양방향 finite automaton은 단방향 finite automaton과 같은 regular language만 인식한다. 상태 수의 succinctness 차이는 가능하지만 새 관계정보를 만들지는 않는다. scanner가 exact substring을 찾으면 suffix/index/retrieval이고, 변수를 저장하면 register/tape다.

canonical GLIM과 TOKEN 사이에는 고정 transducer가 있으므로 TOKEN scanner도 같은 query를 상수 overhead로 실행한다. 자연 관계가 GLIM component law와 정렬된다는 별도 증거 없이는 TRUE ownership 하한이 0이다.

판정: `REJECT_REGULAR_RESCAN__TIME_MEMORY_TRADE_ONLY`.

## 후보 B — factorized symbolic provenance graph

raw occurrence와 causal proof를 tuple로 쓰되 공통 subproof와 Cartesian product를 factor DAG로 공유한다.

```text
State: factorized occurrence/proof DAG
Write: (address,value,time) base tuple 추가
Compose: union, product, existential join, canonical factorization
Read: query restriction 뒤 provenance 합산
Credit: proof terminal의 legal-choice NLL
LegalOutput: GLIM-C branch normalization
```

### 환원

factorization은 join 결과의 중복을 크게 줄일 수 있지만 base tuple과 query relation은 입력으로 필요하다. raw text에서 relation type을 못 만들면 exact occurrence ledger이고, relation을 program search로 만들면 Cycle63/84/101이다. 이는 RAPI proof DAG의 저장 최적화지 address/query birth가 아니다.

판정: `REJECT_FACTOR_GRAPH__COMPRESSION_NOT_GROUNDING`.

## 후보 C — copyless string/register transducer

유한 control과 소수의 string register에 raw GLIM span을 무손실로 운반하고 현재 query에서 필요한 register를 고르는 방법이다.

```text
State: finite control + K GLIM string registers
Write: copyless append/move
Compose: register substitution composition
Read: query와 register content의 equality/regular test
Credit: transition 선택의 next-choice loss
LegalOutput: GLIM-C branch normalization
```

### 환원

copyless SST는 deterministic two-way transducer와 동표현이고 composition에 닫혀 있어 형식적 Compose는 좋다. 그러나 string register는 실제 입력 길이에 따라 물리 bit가 자란다. 표준 write-only register만 쓰면 current query로 content를 선택할 수 없고, equality/random access를 추가하면 register automaton·pointer memory가 된다. K개만 두면 동시 binding 용량이 K로 고정되고 TOKEN도 동일 구현이 가능하다.

판정: `REJECT_REGISTER_TRANSDUCER__BOUNDED_BINDING_OR_GROWING_TAPE`.

## 근본·형식·공학 카드

```text
근본 구조:
  세 후보 모두 GLIM legal stream을 손실 없이 운반할 수 있으나 canonical proper-part가
  nonlocal relation을 줄인다는 새 법칙은 없음.

형식 계약:
  regular rescan과 SST는 합성 가능, factor DAG는 relational composition 가능.
  하지만 address/query 생성과 GLIM ownership이 비어 있음.

공학 경로:
  rescan은 memory를 O(n) read time으로, factor DAG는 join redundancy를 DAG size로,
  SST는 K control과 growing string bytes로 교환한다. 같은 품질 우위는 미확인.

generic 부분:
  automata, database factorization, register transduction 전부 generic.

GLIM 고유분:
  legal output 외에는 TRUE가 TOKEN/SHUFFLE보다 작은 state/rule을 갖는 증거 없음.

미확인 주장:
  자연 BPC, Transformer 우위, total memory/latency/energy 우위.
```

## 결론

세 갈래는 Cycle108의 구멍을 메우지 못한다. 특히 `과거를 다시 읽으면 growing state를 피할 수 있다`는 겉보기 탈출은 실제로 raw prompt tape와 반복 scan 비용을 쓰며, regular/equality query 자체는 canonical GLIM 소유가 아니다.

다음 이론 감사는 representation 이름이 아니라 다음 단 하나를 찾는다.

```text
natural predictive relation의 finite-sample circuit/sample complexity가
canonical GLIM에서 matched TOKEN/SHUFFLE보다 직접 작아지는 구성적 증거
```

그 증거 전에는 코드·CPU oracle·GPU를 열지 않는다.

## 1차 근거

- Two-way finite automata가 regular language와 동표현: https://doi.org/10.3233/FI-2013-879
- copyless SST와 deterministic two-way transducer 동표현: https://arxiv.org/abs/1412.0537
- copyless SST composition: https://arxiv.org/abs/2209.05448
- factorized database의 join/provenance factorization: https://www.cs.ox.ac.uk/dan.olteanu/papers/o-beyondnp16.pdf
