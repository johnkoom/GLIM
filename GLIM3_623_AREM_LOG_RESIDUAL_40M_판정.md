# GLIM3 623 판정

## 결론

**PASS — `GLIM3_623_AREM_LOG_RESIDUAL_SCALE_SIGNAL`**

40M exact memory와 GLIM3-101을 확률로 더하는 기존 선형 혼합보다,
로그확률 공간에서 결합하는 AREM 판이 heldout BPC를 **0.05595** 더 낮췄다.

| 팔 | heldout BPC |
|---|---:|
| A: frozen GLIM3-101 | 3.59352 |
| M: exact memory | 3.53248 |
| B: 선형 확률 혼합 | 3.31077 |
| C: AREM 로그결합 | **3.25482** |

- AREM 전체 이득(A 대비): **+0.33870 BPC**
- AREM 고유 추가 이득(B 대비): **+0.05595 BPC**
- C-B paired window bootstrap 95% CI: **[-0.06695, -0.04510]**
- 64개 창 중 C 승률: **87.5%**
- 최적 선형 memory weight: 0.575
- 최적 AREM log weight: 0.375

## 계약 감사

- GLIM3-612와 같은 0–40M memory, 40–45M calibration, 45–50M test 구간
- 같은 612 시작점, seq 256, calibration 4,096토큰, test 16,384토큰
- 612 재현 오차: body 0.00026 BPC, 선형 혼합 0.00033 BPC
- dense memory와 직접 target lookup 최대 오차: 9.61e-8
- 확률합 최대 오차: 2.39e-7

## 어디서 먹혔나

order-5 문맥이 1–2회뿐인 희소 구간에서 선형 혼합보다 **+0.15642 BPC**로 가장 크게 먹혔다.
unseen, 3–10회, 10회 초과 구간에서도 전부 이겼다. 즉 특정 구간 착시가 아니다.

## 정직한 경계

이번에 살아난 것은 **AREM의 결합 엔진**이다. exact full address memory는 본 어휘 안에서
token-ID memory와 동형이므로, 이것만으로 GLIM 고유 승리라고 부를 수는 없다.
또한 생성 품질, 2G 스케일, BPC 1.5, Transformer 우위는 아직 증명하지 않았다.

원자료: `GLIM3_623_AREM_LOG_RESIDUAL_40M_LOCAL.json`

