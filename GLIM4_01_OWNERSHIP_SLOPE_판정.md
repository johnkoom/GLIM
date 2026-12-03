# GLIM4-01 소유권·기울기 오라클

날짜: 2026-09-03
판정: `ORACLE_OWNERSHIP_SLOPE`
코드: `GLIM4_01_OWNERSHIP_SLOPE_ORACLE_LOCAL.py`
결과: `GLIM4_01_OWNERSHIP_SLOPE_ORACLE.json`

순수 4-01 last-64 projected BPC. CDSA mix 아님. 몸 아님.

## 절대 BPC (1024 linspace)

| train | TRUE | SHUFFLE | TOKEN |
|---:|---:|---:|---:|
| 1M | 4.9976 | 5.0839 | 5.0571 |
| 10M | 4.0966 | 4.2131 | 4.1070 |
| 30M | 3.8299 | 3.8960 | 3.8906 |

1M·10M은 `CDSA_FAR_*_ARMS` local과 일치. 30M SHUFFLE/TOKEN은 이번에 처음 쟀다.

## 기울기 (BPC 낙차, 클수록 가파름)

| arm | 1→10 | 10→30 |
|---|---:|---:|
| TRUE | **0.901** | **0.267** |
| SHUFFLE | 0.871 | 0.317 |
| TOKEN | 0.950 | 0.216 |
| T64 | **1.301** | **0.341** |

## 게이트

- TRUE < SHUFFLE·TOKEN: **세 스케일 모두 통과** (소유권 OK)
- 1→10 T64 이김: **실패** (부족 **0.400**)
- 10→30 T64 이김: **실패** (부족 **0.074**)

소유권은 살아 있지만 기울기 목표는 아직이다. SHUFFLE은 10→30만 TRUE보다
가파르고, TOKEN은 1→10만 더 가파르다 — canonical 주소가 기울기 전체를
소유하지는 않는다.

목표 승리 보고 조건(양쪽 기울기 > T64)은 **미충족**.
