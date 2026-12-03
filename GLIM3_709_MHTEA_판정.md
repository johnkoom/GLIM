# GLIM3-709 MHTEA 판정

## 결론

`KILL_MHTEA_PRODUCT_OWNERSHIP_FAIL`

동적 미래예측 사건상태는 강했다. 그러나 세 시간지평 부분주소의 조립은 같은 768칸
flat 상태를 이기지 못했다.

| 팔 | untouched 2M BPC |
|---|---:|
| EXACT_TOP_CONTEXT (8,192 rows) | **4.710766** |
| FLAT768 | **4.733427** |
| MHTEA (3x256 rows) | 4.734149 |
| EXACT_BIGRAM | 4.931124 |
| TOKEN | 5.147358 |
| SHUFFLE | 5.201035 |

- 동적 상태 utility: bigram 대비 `+0.19698 BPC`.
- 학습주소 소유: TOKEN/SHUFFLE 대비 `+0.41321/+0.46689 BPC`.
- 조립 소유 실패: FLAT768이 MHTEA보다 `+0.00072 BPC` 우수.
- 용량효율 신호: 768-row가 8,192-row exact 상한에 `0.02338 BPC`까지 접근.
- full tuple unique rate는 `0.689`, 등록선 `0.95` 실패.

## 닫는 범위

서로 다른 미래지평을 독립 clustering한 뒤 같은 다음글자 확률장부 세 개를 기하평균하는
방식은 flat predictive state의 재표기다. 지평·상태수·온도 조정은 하지 않는다.

살아남은 원리는 **시간에 따라 태어나고 사라지는 train-only predictive event state**다.
다음 후보는 세 주소가 같은 분포를 중복 설명하지 않고, 앞 단계의 log-probability 오류만
다음 단계가 교정하는 순차 오류수정 주소여야 한다.

## 근거

- `GLIM3_709_MULTI_HORIZON_TEMPORAL_EVENT_ADDRESS_AUDIT.py`
- `GLIM3_709_MHTEA_SMOKE.json`
- `GLIM3_709_MHTEA_AUDIT.json`
