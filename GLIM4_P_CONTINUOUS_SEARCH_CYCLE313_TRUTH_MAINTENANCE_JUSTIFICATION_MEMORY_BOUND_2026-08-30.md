# GLIM4-P continuous search — Cycle 313

## 주제

Cycle309의 sparse fluent current state에 justification/dependency를 붙이는 JTMS/ATMS가 additions, contradictions와 retractions를
raw history replay 없이 국소 갱신하는 비벡터 분산기억 핵이 될 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  Cycle309의 current fluent map은 sparse하고 exact하지만 source contradiction와 retroactive correction이 들어오면
  무엇을 철회하고 어떤 파생값을 무효화할지 알 수 없다.

후보의 직접 메커니즘:
  각 belief node에 antecedent justification 또는 minimal assumption environments를 연결하고,
  source/event assumption의 추가·철회가 닿는 dependents만 propagate한다.

직접 측정값:
  belief/justification/assumption/nogood 수, update가 방문한 dependency edges, full replay 대비 update cost,
  label environment 폭, current-query accuracy, delayed correction accuracy, TRUE/SHUFFLE/TOKEN.

성공 시 달라지는 것:
  모든 과거 문장을 재실행하지 않고도 정정의 영향 범위를 따라 current beliefs를 exact 갱신한다.

범위 보존:
  supplied proposition/rule maintenance와 raw semantic address/rule birth를 분리한다.
```

## 성공 원리에서 유도한 최강 가설

```text
검증된 성공 원리 A:
  Cycle309의 initiation/termination + inertia는 unchanged intervals를 exact하게 제거한다.

검증된 성공 원리 B:
  GLIM-C는 exact legal evidence span과 execution dependency를 보존한다.

새 상태 불변량 후보:
  current belief value + 그 값을 지지하는 minimal live source/event assumption set.

고유 예측:
  sparse corrections가 들어오는 supplied domain에서는 full event-log replay보다 dependency-local update가 작다.

가장 싼 반례:
  proposition/rule identity가 외부 공급이고 environments가 폭발하거나 GLIM controls와 동형이면 complete 후보로 승격하지 않는다.
```

## 문헌상 실제 양성

Doyle의 TMS는 problem solver가 만든 deductions와 justifications를 별도 subsystem에 모아 belief와 dependency를 유지하고,
contradiction이 생기면 dependency-directed하게 관련 beliefs를 갱신한다.

de Kleer의 ATMS는 각 datum에 그것이 성립하는 minimal assumption environments를 label한다. 하나의 global consistent state만 유지하지 않고
서로 모순되는 contexts를 동시에 나타낼 수 있으며, context membership을 assumption-set subset test로 바꾼다. 논문 자체도 TMS를 모든
inferences의 cache로 설명하고, ATMS label은 problem-solver-supplied justifications에서 계산된다고 명시한다.

- Jon Doyle, *A Truth Maintenance System*, Artificial Intelligence 12 (1979), 231–272:
  https://doi.org/10.1016/0004-3702(79)90008-0
- Johan de Kleer, *An Assumption-Based TMS*, Artificial Intelligence 28 (1986), 127–162:
  https://doi.org/10.1016/0004-3702(86)90080-9
- author-hosted paper:
  https://www.dekleer.org/Publications/An%20Assumption-Based%20TMS.pdf

따라서 proposition/rule/source identity가 supplied인 sparse dynamic domain에서는 current facts, derivations와 corrections를
nonvector justification graph로 보존하고 affected subgraph만 재계산하는 real dynamic-memory positive가 있다.

## 결정적 경계

### 1. TMS는 reasoning cache이지 semantic learner가 아니다

ATMS가 받는 것은 이미 명명된 nodes, assumptions와 problem-solver-supplied justifications다. raw GLIM bitstream에서 어떤 span이 동일 entity,
fluent, event 또는 source인지, 어떤 antecedents가 어떤 conclusion을 지지하는지는 외부 problem solver가 먼저 정해야 한다.

```text
fixed propositions/rules  -> exact TMS executor
all span propositions     -> occurrence/provenance ledger
learned justifications    -> ILP/RAPI/program search
latent learned nodes      -> HMM/PSR/vector or partition learner
```

TMS는 existing inference를 두 번 하지 않게 cache하지만 Write address/value와 rule을 발명하지 않는다.

### 2. contradiction은 어느 믿음을 버릴지 결정하지 않는다

`A`와 `not A`가 서로 다른 sources에서 오면 dependency graph는 어느 conclusions가 영향을 받는지 exact 표시할 수 있다. 하지만 어느 source를
신뢰할지, 둘 다 alternative contexts로 둘지, 최신값/권위/최소변경 중 무엇을 택할지는 preference, priority, cost 또는 revision policy다.
그 policy가 없으면 single predictive state가 없고, policy를 넣으면 semantic prior가 외부에서 들어온다.

### 3. ATMS label은 가능한 세계 장부가 될 수 있다

n개의 independent binary assumptions가 있고 각 조합이 query-distinct하면 contexts는 `2^n`개다. ATMS는 minimal environments와 nogoods를
공유해 many cases를 줄이지만 arbitrary coupling에서는 한 node label 자체가 많은 incomparable environments를 가질 수 있다.

de Kleer도 ATMS 효율이 relevant environments 수에 직접 좌우되고 resource dominance를 피하려면 representation care와 garbage collection이
필요하다고 설명한다. shared labels는 exact compression opportunity이지 worst-case information 삭제가 아니다.

### 4. correction-locality와 memory size는 다른 문제다

dependency가 sparse하면 한 correction의 propagation은 affected subgraph 크기에 비례할 수 있다. 그러나 every distinct assertion,
justification, source assumption과 conflict explanation은 graph에 남는다. current-only value만 남기면 why/source/retraction 가능성을 잃고,
정정을 exact 지원하려고 provenance를 남기면 ledger가 data와 함께 자란다.

즉 update가 local해지는 real engineering gain은 있지만 arbitrary fact count의 state lower bound를 없애지 않는다.

### 5. append Compose는 global identities와 cross-boundary rules가 필요하다

segments A와 B가 독립적으로 만든 labels를 합치려면 같은 proposition/source assumption의 global identity를 맞추고 A nodes를 antecedent로 하는
B justifications를 연결해야 한다. B의 nogood가 A environment를 무효화할 수 있으므로 compiled belief labels를 단순 union할 수 없다.

base nodes + justification edges를 union하는 것은 가능하지만, 이는 complete dependency ledger를 합치는 것이고 final labels를 다시 propagate해야
한다. fixed-size semantic summary의 associative Compose는 아니다.

### 6. prediction·Credit·LegalOutput는 별도다

TMS의 IN/OUT 또는 environment-set semantics는 normalized next-choice distribution이 아니다. conflicting contexts를 prediction으로 합치려면
weights/source reliabilities와 likelihood가 필요하다. next-bit loss는 existing justification의 utility를 평가할 수 있지만 missing proposition/rule
vocabulary를 만들지 않는다.

GLIM legal spans를 evidence nodes로 쓰고 derived current belief를 legal branch score에 결합할 수는 있다. 그러나 bijective GLIM code가
truth dependencies를 제공하지 않으며 TOKEN/character stream도 같은 TMS를 실행할 수 있다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  supplied proposition nodes, source/event assumptions, justification DAG/hypergraph,
  JTMS IN/OUT status 또는 ATMS minimal environments/nogoods, current fluent values.

Write(address,value):
  supplied belief address에 assumption/justification을 추가하고 dependent labels를 propagate한다.
  raw semantic address/value/rule birth는 FAIL.

Compose(S_A,S_B):
  globally identified base nodes와 all justification edges의 union은 가능하다.
  compiled labels의 independent fixed summary Compose는 cross-boundary dependencies/nogoods 때문에 FAIL.

Read(query,state):
  supplied proposition/fluent query의 current support, contradiction와 why/source dependency를 exact 읽을 수 있다.
  raw query grounding은 외부다.

Credit:
  consistency와 dependency reachability는 correction propagation을 준다.
  preference, probabilities와 predictive rule learning은 없다.

LegalOutput:
  maintained belief를 GLIM-C legal branch distribution에 별도 compiler로 결합해야 한다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM legal spans와 execution edges는 evidence/justification carriers가 될 수 있다.
  orthographic dependency와 semantic entailment dependency는 동일하지 않다.

형식 계약:
  support tracking, belief choice, semantic grounding, prediction을 분리한다.
  TMS가 직접 푸는 것은 첫 항이다.

공학 경로:
  full replay 대비 affected-edge visits, graph bytes, max/total environments와 correction latency를 함께 센다.
  local update만 보고 provenance memory를 숨기지 않는다.

generic 부분:
  JTMS/ATMS, dependency-directed update, provenance graph, belief revision policy.

GLIM 고유분:
  exact legal evidence span과 executable dependency carrier 후보뿐이다. semantic node/rule ownership은 미확인이다.

미확인 주장:
  raw canonical GLIM structure가 controls보다 작은 semantic justification graph를 자생시킨다.
```

## Cycle309와 결합했을 때의 정확한 진전

```text
Cycle309:
  supplied event/fluent law 아래 active facts + sparse changes로 current state를 exact 유지.

Cycle313:
  supplied propositions/justifications 아래 source retraction의 affected consequences만 국소 갱신.

결합 양성:
  Event Calculus fluent map + TMS justification graph
  = nonvector current semantic state + sparse change + exact dependency-local correction.

남은 단일 핵심:
  raw GLIM bits에서 proposition/entity/event/query address와 justification rule을 birth하고 predictive Credit하는 법.
```

이 결합은 이전의 flat giant ledger보다 구조와 update locality가 낫다. 하지만 arbitrary learned facts와 justifications의 realized information을
없애는 압축 정리가 아니며, 완성 GLIM-P가 아니라 supplied-schema memory kernel이다.

## 최종 판정

`NEW_TRUTH_MAINTENANCE_JUSTIFICATION_MEMORY_BOUND__GIVEN_SUPPLIED_PROPOSITION_SOURCE_ASSUMPTION_AND_JUSTIFICATION_IDENTITIES_A_JTMS_OR_ATMS_CAN_CACHE_DERIVATIONS_TRACK_THEIR_DEPENDENCIES_AND_PROPAGATE_ADDITIONS_CONTRADICTIONS_OR_RETRACTIONS_THROUGH_ONLY_THE_AFFECTED_SUBGRAPH_INSTEAD_OF_REPLAYING_THE_FULL_HISTORY__ATMS_MINIMAL_ASSUMPTION_ENVIRONMENTS_AND_NOGOODS_CAN_REPRESENT_MULTIPLE_INCONSISTENT_CONTEXTS_AND_SUPPORT_EXACT_CONTEXT_OR_WHY_QUERIES__COMBINED_WITH_CYCLE309_EVENT_CALCULUS_THIS_YIELDS_A_REAL_NONVECTOR_DYNAMIC_MEMORY_KERNEL_WITH_SPARSE_CHANGE_CURRENT_STATE_AND_DEPENDENCY_LOCAL_CORRECTION__THE_TMS_RECEIVES_PROBLEM_SOLVER_SUPPLIED_NODES_ASSUMPTIONS_AND_JUSTIFICATIONS_AND_DOES_NOT_CREATE_ENTITY_FLUENT_EVENT_SOURCE_QUERY_ADDRESSES_OR_SEMANTIC_RULES_FROM_RAW_GLIM_BITS__CONTRADICTION_DEPENDENCY_IDENTIFIES_AFFECTED_BELIEFS_BUT_DOES_NOT_CHOOSE_WHICH_SOURCE_OR_CONTEXT_TO_PREFER_WITHOUT_AN_EXTERNAL_REVISION_POLICY_COST_OR_PROBABILITY__N_INDEPENDENT_ASSUMPTIONS_CAN_INDUCE_TWO_TO_THE_N_QUERY_DISTINCT_CONTEXTS_AND_A_NODE_LABEL_CAN_HAVE_MANY_INCOMPARABLE_MINIMAL_ENVIRONMENTS__LOCAL_CORRECTION_COST_DOES_NOT_REMOVE_LINEAR_OR_WORSE_STORAGE_OF_DISTINCT_ASSERTIONS_JUSTIFICATIONS_SOURCES_AND_PROVENANCE__INDEPENDENT_SEGMENT_LABELS_DO_NOT_COMPOSE_WITHOUT_GLOBAL_NODE_IDENTITIES_CROSS_BOUNDARY_JUSTIFICATIONS_NOGOODS_AND_REPROPAGATION_WHILE_UNIONING_ALL_BASE_NODES_AND_EDGES_IS_A_GROWING_DEPENDENCY_LEDGER__TMS_STATUS_OR_ENVIRONMENT_SETS_DO_NOT_SUPPLY_NORMALIZED_NEXTCHOICE_PROBABILITIES_PREDICTIVE_CREDIT_OR_RAW_RULE_BIRTH__GLIM_C_SUPPLIES_EXACT_LEGAL_EVIDENCE_AND_EXECUTION_CARRIERS_BUT_TOKEN_OR_CHARACTER_STREAMS_CAN_RUN_THE_SAME_TMS__PROMISING_SUPPLIED_SCHEMA_MEMORY_COMPONENT__NO_COMPLETE_ADDRESS_VALUE_QUERY_RULE_BIRTH__NO_READY_CANDIDATE`

상태는 `NEW_DEPENDENCY_LOCAL_CORRECTION_POSITIVE__EVENT_CALCULUS_PLUS_TMS_MEMORY_KERNEL__SEMANTIC_NODE_AND_RULE_BIRTH_UNSOLVED__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 314

Cycle309+313 결합에서 남은 병목을 하나로 고정한다. raw GLIM의 legal spans 사이에서 **predictive contradiction certificate**가 반복될 때만
새 proposition/justification node를 만들고, 그 node가 없으면 설명할 수 없는 future legal-choice loss 감소를 certificate로 삼아 semantic rule
birth를 제한할 수 있는지 감사한다. 이는 unrestricted RAPI나 surprise gate가 아니라 existing TMS에서 최소 새 node/rule의 필요성을 증명하는
conservative extension test다. 그러나 observational equivalence, arbitrary predicate naming, exhaustive rule search, verification-only Credit,
TOKEN 동형 또는 Cycle84/86 certified synthesis 반복이면 즉시 닫는다.
