# GLIM4-P 연속 이론탐색 19차 — Petri 다중집합 상태 환원

작성일: 2026-08-29  
상태: `CYCLE_19_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_19
```

## 후보

한 LIFO stack 대신 동시에 열린 여러 예측 의무를 bounded place의 정수 token 수로
보존하는 GLIM Petri predictor.

- State: `S_t = (m_t, g_t)`, `m_t in N^K`는 marking, `g_t`는 GLIM-C state
- Write: 관측 GLIM bit가 enabled transition을 발화해 정수 incidence만큼 consume/produce
- Compose: transition sequence의 firing relation 합성
- Read: 현재 enabled된 다음 합법 bit transition의 확률
- Credit: next-sequence NLL과 train-only process-discovery split/merge
- LegalOutput: GLIM-C가 허용한 transition만 정규화

## 비동형성 검사

plain Petri/VASS 상태는 고정 place 수의 비음수 정수 counter다. GAST의 단일 LIFO와 달리
서로 교차하는 여러 종류의 의무 수를 보존할 수 있고, 물리 memory는 counter당 `O(log t)`다.
따라서 단순 finite-state나 한 stack과는 형식적으로 다르다.

## 결정적 한계

1. marking은 같은 종류 token의 순서와 정체를 지운다. `누가 누구와 결속됐는가`를 읽을 수 없다.
2. identity를 보존하는 colored token을 넣으면 active relation마다 name/value payload가 필요해
   register/slot/ledger 계열로 돌아간다.
3. place를 관계마다 늘리면 graph ledger다.
4. place 수를 고정하면 표현하는 것은 소수 의무 종류의 commutative count뿐이다.
5. process mining은 관측 event label과 trace boundary가 주어진 업무 log에서 process net을
   발견한다. raw GLIM 자연문에서 의미 event와 transition을 식별하는 장치를 주지 않는다.
6. canonical GLIM bit가 어떤 의미 의무를 consume/produce하는지 알려 준다는 자연 증거도 없다.

## 과거 대조

- GAST는 명시된 stack algebra를 합성에서 통과했지만 자연 clause가 PUSH/POP을 식별하지 못했다.
- GTRS는 identity 축을 명시했을 때만 binding을 보존했고, 자연 Write/Query discovery는 비었다.
- reusable canonical law mass는 `0.002122 choice-BPC`뿐이었다.

Petri marking은 GAST의 LIFO 한계를 고치지만 GTRS의 identity와 자연 event discovery를 동시에
고치지 못한다.

## 판정

`BLOCKED_NO_BINDING__PLAIN_COUNTERS_LOSE_IDENTITY__COLORED_NET_IS_LEDGER`

남기는 비동형 조건: 새 후보는 `순서 없는 count`, `LIFO`, `named row` 어느 것으로도
환원되지 않으면서 relation identity를 압축해야 한다.
