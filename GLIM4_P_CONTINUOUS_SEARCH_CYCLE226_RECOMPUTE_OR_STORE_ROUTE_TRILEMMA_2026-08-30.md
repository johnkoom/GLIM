# GLIM4-P 연속탐색 Cycle 226 — recompute-or-store route 삼분경계

날짜: 2026-08-30  
판정: `NEW_ROUTE_TRILEMMA__INDEX_TRICKS_ONLY_MOVE_COST__ONLY_A_SHARED_GENERATIVE_LAW_CAN_REMOVE_PAIR_STORAGE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 범위

이것은 모든 계산모델에 대한 새 정리를 주장하지 않는다. 현재 GLIM 계약처럼 frozen relation state에서
later query로 value row를 찾는 deterministic nonvector Gather의 운용형을 분해한다.

## 세 lookup 계열

```text
1. exact key:
   query가 한 주소를 직접 계산한다.
   비용 = shared key law 또는 exact literal address.
   장애 = Cycle222의 support-component collapse와 pair site.

2. bounded list:
   query가 정답을 포함하는 후보목록을 계산한다.
   비용 = pair-support/index bits + candidate degree + final selector.
   장애 = Cycle225의 edge birth와 high-degree hub.

3. adaptive lookup:
   query가 이전 memory answer에 따라 다음 cell/predicate를 선택한다.
   비용 = split predicate/index/node bits + probe depth.
   장애 = predicate가 relation-dependent면 index ledger이고, fixed면 arbitrary source binding을 만들지 못한다.
```

static data structure의 cell-probe 관점에서도 data를 memory에 부호화하고 query가 제한된 cell을 읽는 문제는
space와 probe 수의 tradeoff다. reciprocal search/retrieval과 forward/inverse operation에도 succinct storage의
추가비용이 남는다는 하한 연구가 있다. adaptive read는 저장정보를 없애는 연산이 아니라 어느 저장정보를
적게 읽을지 정하는 연산이다.

randomized hash/filter/sketch도 이 분해를 벗어나지 않는다.

```text
false positive 허용 -> bounded list
collision-free hash  -> exact index
similarity hash      -> learned/vector similarity route
재질문/다단계 probe   -> adaptive index
```

## lookup 밖의 유일한 탈출축

pair별 route를 저장하지 않으려면 source와 query에서 relation을 다시 계산하는 작은 law `P`가 있어야 한다.

```text
P(source GLIM observables) -> route/value instruction
P(query  GLIM observables) -> inverse route/read instruction
```

즉 선택지는 `recompute relation` 또는 `store relation`이다. law가 설명하지 못한 임의 content는 정보가
사라질 수 없으므로 exception ledger에 남는다.

```text
State = small shared P + compressed residual pair/value ledger
```

이 구조는 목표 방향과 정확히 일치하지만, `P`의 birth를 program search, anti-unification, graph grammar로
채우는 것은 Cycle15·20·68·168에서 이미 닫혔다. 짧은 ground-truth law, executable exact reward, raw
source-query pairing 중 하나가 외부에서 공급되지 않으면 search syntax만 생기고 relation law는 생기지 않았다.

## 성공한 장부 공학과의 결합 판정

SDTL/RPPER/FPE의 성공은 이 경계를 어기지 않고 store 쪽 비용을 exact하게 줄였다.

```text
SDTL  = 겹치는 literal address topology 공유
RPPER = 같은 exact posterior value 공유
FPE   = fallback과 출력이 exact 동일한 redundant row 제거
```

실측 완료된 SDTL+RPPER는 100M에서 `504,175,185 B -> 78,156,364 B`, exact query p95 `6.533us`다.
이는 사용자 제안의 `GLIM bit learner + efficient ledger` 중 ledger 절반이 실제로 성립했음을 뜻한다.
하지만 matched audit에서 TRUE topology가 SHUFFLE/TOKEN보다 작지 않았고 예측함수도 바뀌지 않았다.

따라서 이 성공원인에서 predictive law를 억지로 만들 수는 없다. 올바른 결합은 다음뿐이다.

```text
learner가 새 shared P를 발견하면:
  P가 설명한 relation rows를 exact 제거/재생성
  남은 rows만 FPE -> SDTL -> RPPER로 저장

learner가 P를 발견하지 못하면:
  현재 SDTL/RPPER exact ledger를 그대로 유지
```

## 여섯 메커니즘

```text
State:       shared bidirectional route law P + FPE/SDTL/RPPER residual ledger
Write:       P로 재생성 불가능한 verified pair/value만 residual에 기록
Compose:     P proof 재검증 + residual union + boundary replay + exact frozen compile
Read:        P direct route; 실패 시 bounded/adaptive residual lookup
Credit:      next-bit NLL + law/index/residual/probe total bits
LegalOutput: GLIM-C legal normalize
```

## 새 후보 관문

이후 `새 index`, `새 hash`, `새 sparse memory`라는 이름은 후보가 아니다. 아래 중 하나를 증명해야 한다.

```text
A. same relation edges를 matched TOKEN보다 짧은 GLIM proper-part law로 재생성
B. same recall에서 residual pair bits와 query probes를 동시에 감소
C. exact prediction 보존 상태에서 relation row를 law로 제거
```

그리고 자연 비국소 질량 `>=5%`, matched conditional gain `>=0.03 BPC`, total description bits 우위를
통과해야 한다.

## 판정

```text
맞음:
  GLIM bit 장부를 효율화하는 공학은 이미 100M exact scale에서 강한 양성이다.
  학습기는 route law, 장부는 value/exception이라는 역할분리가 맞다.

틀림:
  adaptive index나 hash가 관계정보를 저장하지 않고 의미를 찾는 새 학습법이다.
  SDTL/RPPER 압축 성공이 곧 GLIM 고유 prediction 또는 semantic 성공이다.

미확인:
  raw GLIM proper-part에서 natural nonlocal pair를 재계산하는 shared bidirectional law P.
```

다음 탐색은 자료구조 이름이 아니라, 언어학적으로 source/query 양쪽에서 실제 반복되고 내용 identity까지
제한하는 observable code가 finite agreement 외에 존재하는지에만 쓴다.

## 1차 출처

- Miltersen et al., *On Data Structures and Asymmetric Communication Complexity*:
  https://www.brics.dk/RS/94/41/
- Golynski, *Cell Probe Lower Bounds for Succinct Data Structures*:
  https://doi.org/10.1137/1.9781611973068.69

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE15_PROGRAM_SEARCH_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE20_ANTI_UNIFICATION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE68_SELF_DUAL_RELATION_QUERY_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE168_CONSOLIDATION_REPLAY_VS_GENERATIVE_LAW_BIRTH_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE202_SDTL_RPPER_INTEGRATION_PASS_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE215_LEARNER_LEDGER_NONREDUNDANCY_GATE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
