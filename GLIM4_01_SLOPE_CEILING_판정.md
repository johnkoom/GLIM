# GLIM4-01 기울기 천장 (칸별)

날짜: 2026-09-03
판정: `ORACLE_SLOPE_CEILING`

aggregate 부족 1→10 **0.400**, 10→30 **0.074**.

## 칸 혼자 고치려면 (solo fix)

| 칸 | n | solo 1→10 need | solo 10→30 need | solo로 1→10? |
|---|---:|---:|---:|---|
| space | 242 | 1.69 | 0.31 | **NO** (headroom 0.77) |
| hangul_far | 270 | 1.52 | 0.28 | YES (headroom 5.43) |
| hangul_novel | 465 | 0.88 | 0.16 | YES |
| hangul_local | 11 | 37.2 | 6.9 | NO |

space는 1→10 낙차 0.174밖에 없어서 **혼자 0.40을 못 메운다**.
far·novel은 headroom은 있지만 hyp 66 identity 천장이
far pointer만으로 slope를 **깎는다**는 걸 보여줌.

## 소유권 (hyp 65)

TRUE < SHUF·TOK 세 스케일 — OK.
기울기 T64 — NO.

몸 아님. JSON만.
