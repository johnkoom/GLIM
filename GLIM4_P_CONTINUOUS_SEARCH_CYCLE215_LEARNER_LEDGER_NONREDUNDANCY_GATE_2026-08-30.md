# GLIM4-P 연속탐색 Cycle 215 — 학습기·장부 비중복 역할 관문

날짜: 2026-08-30  
판정: `NEW_DESIGN_INVARIANT__LEARNER_MUST_ROUTE_OR_COMPRESS_NOT_DUPLICATE_LEDGER_OUTPUT`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 사용자 제안의 정확한 채택

```text
GLIM bit 학습 알고리즘 + GLIM bit 장부 알고리즘
```

의 분리는 맞다. 그러나 둘을 독립 next-bit predictor로 만들어 확률을 섞으면 이미 실패한
`GLIM4-B/SLL`과 동형이다. 새 결합은 역할이 겹치지 않아야 한다.

```text
Learner: raw GLIM에서 재사용 가능한 route/law를 학습
Ledger:  route가 가리킨 relation value와 law의 예외를 보존
Compiler: 선택된 증거를 합법 GLIM 출력으로 정규화
```

## 직접 실패증거

SLL 1M에서 구조학습기와 exact 장부를 같은 출력공간에서 Bayesian mixture했다.

```text
TRUE exact ledger BPC     5.084151
TRUE structural BPC       6.108953
TRUE mixture BPC          5.084151
all five support-bin ledger weights = 1.0
mixture gain over ledger  ~= 0
```

저장비용 `1,892,128 B`를 더 썼지만 구조학습기는 장부 miss에서도 선택되지 않았다. 이는
`학습기와 장부를 붙였다`는 구조만으로는 이득이 생기지 않는 직접 반례다.

반대로 성공한 SDTL/FPE/RPPER는 장부와 경쟁하는 두 번째 predictor를 추가하지 않았다.

```text
SDTL: 주소 topology를 exact factorization
FPE:  fallback과 posterior가 정확히 같은 row 제거
RPPER: 반복 posterior value를 exact palette로 공유
```

세 방법은 예측함수를 바꾸지 않고 address/value 중복만 제거해 `504,175,185 B -> 78,156,364 B`를
달성했다. 성공원인은 출력 혼합이 아니라 **장부의 비중복 분해**다.

## 비중복 조건

현재 local ledger를 `L`, 새 학습기 상태를 `U`, 정답 legal choice를 `Y`라 한다. 학습기 추가는
다음 둘 중 하나를 사전 증명해야 한다.

```text
Prediction route:
  I(Y ; Gather_U | L, exact suffix, local base) >= 0.03 BPC

Exact storage route:
  P_new(Y|H) = P_L(Y|H) for every legal history H
  and bits(U + route + residual ledger) < bits(L)
```

첫째가 아니면 새 예측정보가 없고, 둘째가 아니면 exact compiler도 아니다. 단순 mixture,
support-bin gate, confidence gate, surprise gate는 이 두 식을 대신하지 못한다.

## 여섯 메커니즘에 고정

```text
State:
  shared route-law U + compressed explicit relation ledger E + GLIM-C state

Write(address,value):
  U가 만든 canonical address에 value sufficient count를 쓰고,
  U로 재생성할 수 없는 address/value만 E에 쓴다.

Compose(S_A,S_B):
  fixed U 아래 count/exception union + boundary replay.

Read(query,state):
  U는 후보 row만 Gather하고, ledger Aggregate만 최종 evidence를 낸다.
  U가 별도 next-bit head로 L과 경쟁하지 않는다.

Credit:
  route의 conditional heldout gain + law/index/exception total bits.

LegalOutput:
  GLIM-C가 선택 evidence를 모든 합법 문자에 proper distribution으로 투영한다.
```

## 근본·형식·공학 판정

- 근본: raw GLIM bit는 route의 입력과 ledger address/value에 직접 남아야 한다.
- 형식: learner가 가리키지 못한 독립 relation 정보는 exception ledger에서 누락하면 안 된다.
- 공학: learner는 full ledger scan을 줄이고, ledger는 learner가 설명 못 한 값을 손실 없이 보존한다.
- 금지: 약한 구조 predictor와 exact ledger의 재혼합, support/weight/bin 재튜닝.
- 미확인: 서로 다른 표면 source/query에서 같은 nonlocal row를 재생성하는 raw GLIM route-law.

## 판정

```text
맞음:
  GLIM bit 학습기와 GLIM bit 장부를 함께 효율화하는 방향.

틀림:
  둘을 같은 next-bit predictor 두 개로 만들어 섞으면 시너지가 난다는 가정.

새 고정 원리:
  learner는 Route/Law, ledger는 Value/Exception, compiler는 LegalOutput만 맡는다.

남은 한 칸:
  observable nonlocal Gather route-law.
```

이 관문은 새 알고리즘의 역할 인터페이스를 좁힌 것이지 자연 성능 후보 완성이 아니다. 새 route-law가
없으므로 코드·학습·GPU는 열지 않는다.

## 내부 근거

- `GLIM4_B_SLL_1M_VERDICT_2026-08-30.md`
- `GLIM4_A_SDTL_RPPER_TRUE_100M_INTEGRATION_VERDICT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE203_RPPER_POSTERIOR_CLASS_NONCONGRUENCE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE214_EXPLICIT_LEDGER_NECESSITY_AND_GATHER_AGGREGATE_SPLIT_2026-08-30.md`
