# GLIM3 622 — AREM 종성 계층 backoff 로컬 판정

## 최종 판정

`GLIM3_622_MEMORY_ONLY_NOT_GLIM`

아렘의 **exact-memory log-residual 결합은 강하게 통과**했지만, GLIM 고유 종성(T)
quotient는 calibration에서 가중치 0으로 꺼졌다. 실제 종성과 빈도대 맞춤 shuffle이
완전히 같았으므로 이번 판은 GLIM 알고리즘 승리가 아니다.

## 동일 heldout 8,192 token

| 팔 | BPC | A 대비 이득 |
|---|---:|---:|
| A frozen GLIM3-101 | 3.51632 | - |
| B 선형확률 exact memory | 3.38572 | +0.13060 |
| C log-residual exact memory | **3.30224** | **+0.21408** |
| D C + 실제 종성 quotient | 3.30761 | +0.20872 |
| E C + shuffled 종성 quotient | 3.30761 | +0.20872 |

- C는 B보다 `+0.08348 BPC` 더 좋았다.
- D는 C보다 `-0.00536 BPC` 나빴다.
- D와 E 차이는 `0.00000 BPC`다.
- calibration 최선 종성 가중치는 `0`; 최선 nonzero 종성 설정도 calibration BPC가
  `3.21287 → 3.21748`로 악화됐다.

## 계약 감사

- checkpoint 어휘의 한글 frame `2,548/2,548` 고유, 충돌 0.
- 종성 shuffle 실제 값 변경률 `90.42%`, 8개 빈도대 안에서 종성 multiset exact 보존.
- memory/calibration/test 구간 비겹침.
- 전체 memory 약 `84.47 MiB`.
- 실행시간 약 `9.0초`.

## 무엇이 살아남았나

살아남은 것은 GLIM 종성 공유가 아니라 다음 결합식이다.

```text
logit = (1-w) * log p_body + w * log p_exact_memory
```

기존 612의 선형확률 혼합보다 body와 memory의 중복 확률을 덜 세어 paired heldout에서
더 좋았다. 다만 full GLIM exact 주소는 token ID와 동형이므로 이 이득을 GLIM 고유
발명이라고 부를 수 없다.

## 다음 판을 연다면

GLIM 고유 축은 여기서 숫자수리하지 않는다. 다음 한 판은 C의 log-residual exact
memory를 40M/16K의 612 동일 창에서 재현해 `+0.083 BPC` 추가이득이 규모에서도
남는지 확인하는 **memory 엔진 판**이다. 그것이 통과해도 GLIM 고유 주장은 별도다.

근거: `GLIM3_622_AREM_T_QUOTIENT_LOCAL.py`,
`GLIM3_622_AREM_T_QUOTIENT_LOCAL.json`.
