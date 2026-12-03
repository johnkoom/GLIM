# GLIM4-P continuous search — Cycle 314

## 주제

existing TMS가 current evidence를 설명하지 못할 때 minimal new proposition/justification node를 만들고 future legal-choice loss 감소로
승격하는 conservative-extension certificate가 raw semantic rule birth를 제한할 수 있는가.

## 가장 강한 형태

```text
candidate u = (new proposition signature, grounding encoder, reconstruction decoder,
               TMS justification path, legal NextChoice path, scalar weight)

채택 조건:
  old theory로 설명되지 않는 evidence를 consistent하게 설명하고,
  raw GLIM leaf intervention에 깨지며,
  held-out future legal-choice NLL + MDL를 개선하고,
  every argument가 proof와 branch score에 necessary하다.
```

이는 contradiction-only symbol이나 prediction-only shortcut을 막는 타당한 certificate 설계다.

## 실패사 대조

Cycle84 `RAPI 인증묶음 Credit 합성`은 이미 더 강한

```text
u_p = (E_p, D_p, H_p, w_p)
```

를 정의했다. `E_p`는 raw grounding, `D_p`는 reconstruction, `H_p`는 legal NextChoice causal path, `w_p`는 predictive scalar다.
grounding/reconstruction/query reachability/argument necessity를 모두 만족하고 NLL+MDL로 atomic promote/drop한다. Cycle314의 TMS
justification edge는 그 certificate 안의 proof path를 다른 이름으로 부른 것이다.

Cycle84의 미해결은 certificate 정의가 아니라 finite candidate space의 combinatorial search와 natural GLIM certificate 부재였다.
Cycle86은 known natural candidates가 다음 삼중조건을 동시에 만족하지 못함을 확인했다.

```text
1. GLIM proper-part necessity
2. nonlocal semantic relation
3. natural corpus mass와 TRUE-control predictive gate
```

TMS contradiction을 trigger로 추가해도 candidate proposition signature, arguments와 grounding alternatives가 줄어들지 않는다. 동일 evidence를
설명하는 observationally equivalent predicates/rules가 많고 contradiction은 그중 어느 abstraction이 future-useful한지 정하지 않는다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  Cycle84 certified bundle set + Cycle313 TMS dependency graph.

Write:
  certified proposition/justification bundle을 atomic promote한다.
  candidate generation은 여전히 exhaustive synthesis다.

Compose:
  fixed theory inference는 가능하나 theory birth는 offline global search다.

Read:
  certified NextChoice proof path가 이미 Cycle84에 정의됐다.

Credit:
  held-out NLL + MDL certificate도 이미 Cycle84에 정의됐다.

LegalOutput:
  GLIM-C legal branch normalization도 이미 Cycle84에 정의됐다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM-C legal base facts를 쓰는 점도 Cycle84와 동일하다.

형식 계약:
  TMS inconsistency는 search trigger이지 predicate identifiability certificate가 아니다.

공학 경로:
  contradiction-triggered pruning의 sound upper bound가 없고 useful non-contradictory rules를 놓칠 수 있다.

generic 부분:
  theory repair, abductive/ILP synthesis, proof certificate, MDL structure search.

GLIM 고유분:
  proper-part necessity와 controls margin이 필요하지만 Cycle86에서 natural oracle이 없었다.
```

## 최종 판정

`BLOCKED_REPEAT__PREDICTIVE_CONTRADICTION_CERTIFICATE_IS_CYCLE84_RAPI_CLOSED_CAUSAL_AUTOENCODING_CERTIFICATE_WITH_A_TMS_INCONSISTENCY_TRIGGER__CYCLE84_ALREADY_ATOMICALLY_BUNDLED_RAW_GROUNDING_ENCODER_RECONSTRUCTION_DECODER_LEGAL_NEXTCHOICE_CAUSAL_PATH_AND_SCALAR_WEIGHT_AND_REQUIRED_GROUNDING_RECONSTRUCTION_QUERY_REACHABILITY_ARGUMENT_NECESSITY_AND_HELDOUT_NLL_MDL_CREDIT__ADDING_A_TMS_JUSTIFICATION_EDGE_DOES_NOT_REDUCE_THE_COMBINATORIAL_CANDIDATE_SIGNATURE_ARGUMENT_GROUNDING_OR_RULE_SEARCH_AND_CONTRADICTION_DOES_NOT_IDENTIFY_WHICH_OF_MANY_OBSERVATIONALLY_EQUIVALENT_PREDICATES_WILL_GENERALIZE__CYCLE86_FOUND_NO_KNOWN_NATURAL_ORACLE_AT_THE_INTERSECTION_OF_GLIM_PROPER_PART_NECESSITY_NONLOCAL_RELATION_AND_SUFFICIENT_NATURAL_MASS_TRUE_CONTROL_GAIN__FIXED_THEORY_INFERENCE_AND_LEGAL_OUTPUT_WERE_ALREADY_DEFINED_WHILE_THE_MISSING_NATURAL_CERTIFICATE_AND_FEASIBLE_SEARCH_BOUND_REMAIN_UNCHANGED__NO_NEW_STATE_WRITE_COMPOSE_READ_CREDIT_OR_LEGALOUTPUT_MECHANISM__NO_READY_CANDIDATE`

상태는 `BLOCKED_REPEAT__CYCLE84_86_CERTIFIED_SYNTHESIS__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 방향

Cycle309+313 결합은 supplied-schema memory kernel로 보존한다. 다음 비동형 탐색은 새 predicate synthesis를 또 바꾸지 않고,
**자연 말뭉치에서 proposition/event/query schema가 명시적으로 드러나는 선언·정정·질문 형식**을 GLIM-C가 외부 parser 없이 legal execution
trace로 추출할 수 있는지 형식언어 경계를 감사한다. fixed template/spanner, application task, tiny mass, TOKEN 동형 또는 Cycle104 explicit
definition 반복이면 닫는다.
