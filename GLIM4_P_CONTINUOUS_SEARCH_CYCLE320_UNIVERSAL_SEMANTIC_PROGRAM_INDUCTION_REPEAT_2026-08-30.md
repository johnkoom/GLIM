# GLIM4-P continuous search — Cycle 320

## 주제

raw GLIM next-choice만으로 supplied ontology 없이 semantic update program을 선택하는 계산가능한 universal induction이 Cycle317의
raw-GLIM-to-DRS compiler를 제공할 수 있는가.

## 이상형 양성

universal prefix machine 위의 program mixture 또는 shortest-description predictor는 hypothesis language에 사람이 특정 semantic ontology를
명시하지 않아도 모든 computable update program을 원리상 포함할 수 있다. 충분한 계산과 적절한 universal prior를 가정하면 raw sequence를
설명·예측하는 DRT-like program도 후보 안에 있다.

이는 `schema-free in hypothesis coverage`라는 이론 양성이지 실행 가능한 algorithm이라는 뜻은 아니다.

## 결정적 선행계보

### Cycle157

Cycle157은 universal bit prediction 경로를 이미 세 갈래로 환원했다.

```text
language-dependent trace supplied
bounded source class supplied
hard program-complexity oracle/assumption
```

time-bounded Kolmogorov universal induction 결과도 complexity 계산 가정 또는 prequential characterization이고 현재 실행 가능한 GLIM
mechanism이 아니었다.

### Cycle101·84

실행 가능한 universal search를 finite DSL/program enumeration으로 자르면 primitive execution semantics와 grammar가 supplied되고 Cycle101의
program-search branch가 된다. semantic predicates, grounding, reconstruction와 NextChoice path까지 certificate로 묶으면 Cycle84 RAPI다.
natural certificate와 feasible search bound가 없는 병목은 바뀌지 않는다.

### 계산가능성과 공학 경계

Solomonoff-style ideal mixture와 plain Kolmogorov shortest program은 일반적으로 computable learner가 아니다. Levin search는 program length에
exponential한 allocation을 하고 candidate runtime까지 곱해지며 natural semantic program의 shortness/fastness bound가 없다. finite budget으로
자르면 선택한 machine/DSL/prior가 사실상 ontology/inductive bias다.

### code invariance

Cycle274는 fixed computable bijective GLIM compiler `phi`에 대해

```text
|K(phi(x)) - K(x)| <= compiler constant
```

이고 Levin-style length+log-time도 bounded-length finite transduction 아래 `O(1)` 차이임을 보였다. 따라서 universal induction은 GLIM과
TOKEN representations를 fixed wrapper로 상호 simulate할 수 있으며 dynamic semantic ownership을 canonical code에 주지 않는다.

### 여섯 메커니즘

```text
State:
  ideal posterior over all programs 또는 bounded enumerated program set.

Write(address,value):
  winning program 내부에는 가능하지만 search algorithm이 semantic address를 직접 제공하지 않는다.

Compose:
  each program semantics가 정의하면 가능하나 mixture/search state는 generic하고 방대하다.

Read(query,state):
  program이 구현하면 가능하나 query representation도 searched program 안에 숨는다.

Credit:
  likelihood + program length는 generic universal credit다.

LegalOutput:
  GLIM-C wrapper로 exact normalize할 수 있다.
```

형식상 모든 mechanism을 구현한 program이 hypothesis space에 있다는 것은 그 program을 계산 가능하고 효율적으로 찾아낸다는 증거가 아니다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM-C is only the fixed universal-machine I/O compiler in this route.

형식 계약:
  ideal universal coverage and computable efficient identification are separate.

공학 경로:
  no finite search bound, candidate runtime bound, memory bound or same-device advantage exists.

generic 부분:
  Solomonoff induction, Kolmogorov complexity, Levin search, MDL program enumeration.

GLIM 고유분:
  fixed legal compiler/OOV representation only; semantic program prior is code-invariant up to wrapper constants.
```

## 최종 판정

`BLOCKED_REPEAT__UNIVERSAL_SEMANTIC_PROGRAM_INDUCTION_REPEATS_CYCLE157_UNIVERSAL_PREDICTION_CYCLE101_PROGRAM_SYNTHESIS_AND_CYCLE84_RAPI_CERTIFICATE_SEARCH__AN_IDEAL_UNIVERSAL_PROGRAM_MIXTURE_CONTAINS_ANY_COMPUTABLE_DRT_LIKE_SEMANTIC_UPDATE_PROGRAM_WITHOUT_NAMING_A_DOMAIN_ONTOLOGY_BUT_THIS_IS_HYPOTHESIS_COVERAGE_NOT_A_COMPUTABLE_EFFICIENT_LEARNER__SOLOMONOFF_AND_PLAIN_KOLMOGOROV_SELECTION_ARE_NOT_GENERAL_COMPUTABLE_MECHANISMS_WHILE_LEVIN_STYLE_SEARCH_PAYS_EXPONENTIAL_PROGRAM_LENGTH_ALLOCATION_AND_CANDIDATE_RUNTIME_WITH_NO_NATURAL_SHORT_PROGRAM_BOUND__FINITE_DSL_OR_RESOURCE_BOUNDED_SEARCH_REINTRODUCES_SUPPLIED_PRIMITIVE_SEMANTICS_GRAMMAR_PRIOR_AND_COMBINATORIAL_ENUMERATION__LIKELIHOOD_PLUS_DESCRIPTION_LENGTH_CAN_SCORE_CANDIDATES_BUT_DOES_NOT_IDENTIFY_OR_EFFICIENTLY_BIRTH_SEMANTIC_ADDRESSES_QUERIES_OR_GROUNDING__CYCLE274_PROVES_THAT_A_FIXED_COMPUTABLE_BIJECTIVE_GLIM_COMPILER_CHANGES_PLAIN_AND_LEVIN_STYLE_DESCRIPTION_ONLY_BY_COMPILER_OR_CONSTANT_RESOURCE_OVERHEAD_SO_TOKEN_PLUS_WRAPPER_CAN_SIMULATE_THE_SAME_UNIVERSAL PREDICTOR__NO_COMPUTABLE_ENGINEERING_PATH_NO_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `BLOCKED_REPEAT__CYCLE84_101_157_274_UNIVERSAL_PROGRAM_SEARCH__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 새 증거원 — Cycle 321

universal/program/grammar search를 더 바꾸지 않는다. 다음에는 **Tsetlin-machine 계열의 finite-state clause learning**이 raw GLIM bit literals에서
vector embedding 없이 high-mass predictive predicates를 local reinforcement로 직접 birth하는지 감사한다. clause는 explicit symbolic rule이고
bitwise hardware 경로가 있지만 fixed window, binary feature vector, no address-value memory, noncompositional segment state, generic TOKEN control,
RAPI clause search 또는 SNN/binarization 재명명이면 즉시 닫는다.
