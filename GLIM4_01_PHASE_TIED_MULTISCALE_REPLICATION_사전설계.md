# GLIM4-01 Phase-Tied Multiscale 독립 복제 사전설계

첫 12.5K test에서 통합 회로는 TRUE gain `0.209465`, 장거리 추가 gain `0.030476`, 장거리
순열 `0.165619`를 냈지만 SHUFFLE/TOKEN margin이 각각 `0.089733/0.092700`으로 문턱보다
약 `0.01` 낮았다. 모델이나 knob를 바꾸지 않고 표본오차인지 구조적 부족인지 판정한다.

- train과 calibration은 원본과 동일.
- 이미 본 test `val[12.5K:25K]`는 버린다.
- 독립 복제 test는 미사용 `val[25K:75K]` 50K로 고정한다.
- 주소 열, tree, weight grid, seed, 대조군, 게이트를 모두 그대로 유지한다.

복제에서도 TRUE gain `>=0.10`, far-over-near `>=0.01`, far 순열 CI95 양수,
SHUFFLE/TOKEN margin 각각 `>=0.10`을 모두 넘어야만 정수 회로 재구현으로 간다.

