# GLIM4-P 연속탐색 Cycle 186 — Transition-Conserved Ledger exact storage 감사

날짜: 2026-08-30  
판정: `GENERIC_EXACT_STORAGE_PASS__CANONICAL_OWNERSHIP_FAIL`

```text
NEW_TRAINING = NO
VALIDATION = NOT_READ
CPU_AUDIT = 138.03 seconds
GPU = NO
```

## 새 exact 불변량

LCC의 key와 count는 독립 row가 아니다.

```text
current key k
observed next bit b
next key = (k << 1) | b
```

따라서 decoder가 이미 가진 live key 집합에서 두 successor의 membership을 계산하면, successor
하나만 live인 row의 기본 bit를 별도 저장하지 않아도 된다. 반대 count가 있는 예외만 bitset에
표시하고 total 또는 exact pair를 block codec으로 저장했다.

## 검증 결과

세 arm 모든 row가 bit-exact 복원됐다. TRUE는 504.17MB에서 374.78MB로 25.66% 줄었고,
SHUFFLE/TOKEN도 25.67%/25.49% 줄었다. matched varint control 대비 topology 자체의 절약은
TRUE/SHUFFLE/TOKEN `1.8119/1.8352/1.9123 bit/row`였다.

## 판정

exact 장부 공학은 성공했다. 그러나 TOKEN이 topology를 더 잘 썼고 TRUE ownership margin은
`-0.100356 bit/row`였다. 그러므로 GLIM 고유 알고리즘, 의미상태, Transformer-size 해결로
승격하지 않는다.

TCL은 `큰 장부 + 작은 실행기` A 경로의 generic backend로만 보존한다. 64→63 backoff는 같은
전이에서 유도할 수 있지만 Cycle21 PPM/CTW 문맥장부의 인접 길이 조정이므로 실행하지 않는다.
전이 동치상태 minimization도 predictive quotient 계열과 동형이라 다시 열지 않는다.

## 근거

- `GLIM4_A_TCL_100M_TRAIN_ONLY_PREREG_2026-08-30.md`
- `GLIM4_A_TCL_100M_TRAIN_ONLY_AUDIT.py`
- `GLIM4_A_TCL_100M_TRAIN_ONLY_RESULT_20260830.json`
- `GLIM4_A_TCL_100M_TRAIN_ONLY_VERDICT_2026-08-30.md`
- `GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_1M.json`
- `GLIM4_GRB_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_LPCO_POST_ORACLE_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE21_CONTEXT_MIXER_REDUCTION_2026-08-29.md`

