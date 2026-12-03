# GLIM4-P 연속 이론탐색 3차 — 삼항결합의 동적기억 환원

작성일: 2026-08-29  
상태: `CYCLE_3_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_3
```

## 출발한 실제 성공

`GLIM3-678 MTT`는 40M, 3 seed에서 TRUE가 BASE, ADDITIVE, TOKEN, SHUFFLE을 모두
이겼다. 평균 multiplicative 고유 이득은 `+0.02566 BPC`, TOKEN/SHUFFLE 대비 소유권은
`+0.02890/+0.03574 BPC`였다.

성공한 정확한 원인은 임의 관계기억이 아니다. 출력의 고정된 `C -> J -> T` 축에서
`J | C`와 `T | CJ`를 곱셈 상호작용으로 읽은 것이다. 주소 종류가 출력축 세 개로 미리
고정되어 있고, 현재 hidden state가 query를 이미 공급했다.

## 후보 — GLIM Triadic Branch Relation State

MTT의 고정 출력 삼항결합을 시간축 동적 관계기억으로 확장한 가장 강한 식을 먼저 쓴다.

```text
State:
  S_t = (g_t, s_t, P_t)

Write(bit a_t):
  s_t = lambda_t * s_(t-1) + (1-lambda_t) * u(a_t)
  P_t = gamma_t * P_(t-1) + (1-gamma_t) * (s_(t-1) outer v(a_t))

Compose(A, B):
  (gamma_B, P_B) o (gamma_A, P_A)
    = (gamma_B gamma_A, gamma_B P_A + P_B)

Read(legal branch b):
  r_t = (P_t q_left(g_t, context)) elementwise_mul q_right(g_t, context)
  score(b) = head_b(r_t)

Credit:
  next legal-choice NLL -> write/read/decay factors

LegalOutput:
  b in Legal(g_t), forced compiler edge has probability 1
```

이 식은 외부 *Generic Triple-Latent Compression*의 pair-memory와 같은 상태대수다. 그
논문도 latent-only state가 associative recall을 개선하지 못했고, recall을 올린 수리는
append-only key-value memory와 similarity query였다.

## 왜 MTT 성공이 동적기억 성공으로 이전되지 않는가

MTT:

```text
주소축 = C/J/T로 고정
content 후보 = 작은 합법 branch 집합
query = generic body hidden이 이미 제공
동시 임의 결속 = 없음
```

동적 관계기억:

```text
주소축 = 문맥마다 새로 생김
content = 임의 lexical/relational value
query = 현재 흐름에서 발견해야 함
동시 결속 = 여러 개
```

`P_t = sum_i k_i outer v_i`이면 `q^T P_t = sum_i (q^T k_i)v_i`다. query-key 직교성이나
별도 selector가 없으면 다른 값이 섞인다. key 폭·rank·slot을 동시 관계 수에 맞춰 늘리면
fast-weight/attention/table이고, append-only KV를 붙이면 거대 장부다.

BITPS는 바로 이 간섭 때문에 prefix는 사용했지만 주소·내용·query 치환에 반응하지 않았다.
GTRS는 분리된 관계축에서 합성은 성공했으나 자연 write/query/credit discovery가 없었다.
따라서 둘을 MTT와 결합해도 새 식별성 불변량은 생기지 않는다.

## 판정

```text
맞음:
  GLIM 출력의 고정 C/J/T 축에서 삼항 곱셈결합은 검증된 성공 원인이다.

틀림:
  그 성공이 시간축의 임의 address-content memory까지 증명한다.

환원:
  MTT 동적 확장 = triple-latent tensor fast-weight.
  retrieval 수리 = append-only KV/attention ledger.

판정:
  BLOCKED_REPEAT__FIXED_OUTPUT_ROLE_IS_NOT_DYNAMIC_ADDRESS
```

이 주기의 탈락은 활성 GOAL의 종료가 아니다. 다음 주기는 row/slot 없이 관계집합을
algebraic syndrome으로 보존하는 유한체 스케치가 정보하한과 credit 문제를 동시에 넘는지
감사한다.

## 근거

- `GLIM3_678_MTT_4X3_판정.md`
- `GLIM4_02_BITPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-28.md`
- `GLIM4_02_GTRS_POST_MECHANISM_WHOLE_HISTORY_AUDIT_2026-08-27.md`
- https://arxiv.org/abs/2606.05175
