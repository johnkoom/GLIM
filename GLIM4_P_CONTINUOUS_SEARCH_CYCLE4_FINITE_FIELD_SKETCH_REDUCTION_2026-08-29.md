# GLIM4-P 연속 이론탐색 4차 — 유한체 관계스케치 환원

작성일: 2026-08-29  
상태: `CYCLE_4_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_4
```

## 후보 — GLIM Finite-Field Relation Syndrome

목표는 relation마다 row/slot을 두지 않고 GLIM bit program을 유한체 원소로 해석해 최대
`K`개의 동적 `address -> content` 결속을 고정 개수 syndrome에 보존하는 것이다.

기호: `a_i, v_i in GF(2^m)`, `K`는 동시 관계 한도, `R`은 현재 관계 multiset,
`sigma_j/tau_j`는 key/content power sum이다.

```text
State:
  S(R) = { sigma_j = sum_(a,v in R) a^j,
           tau_j   = sum_(a,v in R) v*a^j } for j=0..2K-1

Write(a, v):
  sigma_j <- sigma_j + a^j
  tau_j   <- tau_j + v*a^j

Compose(A, B):
  S(A multiset_union B) = S(A) + S(B)

Read(query a):
  decode keys from the syndrome polynomial;
  solve the finite-field Vandermonde system for values;
  return the value paired with a

Credit:
  Delta_write = NLL_without_write - NLL_with_write
  write policy receives only this next-choice counterfactual credit

LegalOutput:
  decoded GLIM program must be accepted by GLIM-C; otherwise no memory vote
```

## 통과한 형식 조건

- GLIM bits can be consumed as field bits without a learned embedding row.
- `Write`와 `Compose`는 XOR/field arithmetic으로 정확히 닫힌다.
- `K` 이하, distinct key, sufficient field precision이면 address-content 복원이 가능하다.
- overload를 검출하고 memory vote를 끄는 계약은 만들 수 있다.

## 결정적 환원

이 상태는 새 의미압축 불변량이 아니라 bounded dictionary의 algebraic encoding이다.

1. `2K`개 field syndrome은 `K`개 pair의 정보량을 그대로 가진다. 관계 수가 늘면 상태도
   `Omega(Km)` bit로 커져야 한다.
2. IBLT와 characteristic-polynomial set reconciliation이 이미 insertion, deletion,
   threshold 이하의 listing/recovery를 제공한다.
3. query 하나를 읽으려 해도 먼저 전체 sparse set을 decode하거나 별도 index를 둬야 한다.
   별도 index는 다시 hash table/slot이다.
4. 같은 key overwrite/delete에는 이전 value 또는 version이 필요하다. 그것을 모르면 history를
   추가 저장해야 한다.
5. 가장 중요한 `언제 무엇을 address/content로 쓸지`는 syndrome이 발견하지 않는다.
   surprise를 write gate로 쓰면 봉인된 F5, learned selector를 붙이면 attention/controller다.
6. 닫힌 어휘에서 GLIM program을 field element로 바꾼 것과 token ID를 field element로 바꾼
   것은 정보적으로 동형이다.

## 판정

```text
State/Write/Compose/Read = bounded dictionary로서는 닫힘
Credit                   = 의미관계 discovery를 닫지 못함
GLIM ownership           = closed vocabulary에서 없음
non-isomorphism          = IBLT/characteristic-polynomial sketch에 실패

VERDICT = BLOCKED_REPEAT__ALGEBRAIC_LEDGER_ENCODING
```

유한체 스케치는 BITPS의 superposition 간섭을 없앨 수 있지만, 그 대가는 관계정보량만큼의
syndrome state와 전부-decoding이다. 즉 정보하한을 우회하지 않고 장부의 표현만 바꾼다.

이 주기의 탈락은 활성 GOAL의 종료가 아니다. 다음 주기는 `무벡터`의 수학적 의미 자체를
재검토한다. 모든 유한상태 기계가 one-hot vector로 표현 가능하므로, 표면 자료형이 아니라
GLIM bit의 causal lineage와 실행 피연산자성을 비동형 기준으로 다시 고정해야 한다.

## 근거

- https://arxiv.org/abs/1101.2245
- https://arxiv.org/abs/1410.2645
- https://arxiv.org/abs/2312.04927
- `GLIM4_02_BITPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-28.md`
- `GLIM4_02_GTRS_POST_MECHANISM_WHOLE_HISTORY_AUDIT_2026-08-27.md`
