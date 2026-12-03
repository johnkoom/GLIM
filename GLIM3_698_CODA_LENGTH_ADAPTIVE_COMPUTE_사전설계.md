# GLIM3 698 — 종성길이 가변연산 사전설계

`CLAC = Coda-Length Adaptive Compute`.

630에서 실제 GLIM 종성 payload 길이 13그룹은 동일 행 multiset 셔플보다 안정적으로
이겼다. 698은 그 신호를 출력 잔차로 다시 쓰지 않고, **문맥별 계산량 배분 규칙**으로
쓸 수 있는지 먼저 감사한다.

## CPU 상한감사

10M train으로 동일한 order-1/order-4 PPM 확률기를 만들고 2M heldout을
cal 1M/test 1M으로 분리한다. 이전 글자의 그룹별로 “order-4가 order-1보다 얼마나
이득인가”를 cal에서만 학습해, test 토큰의 25%에만 깊은 계산을 배분한다.

팔:

- `TRUE`: 실제 GLIM 종성 payload 길이
- `SHUFFLE`: 630 방식의 빈도대 보존 frame row 완전 셔플
- `TOKEN`: 이전 완성글자 ID별 그룹
- `FREQ`: 동일 개수 빈도등분 그룹

모든 팔은 같은 order-1/order-4 확률, 같은 cal/test, 같은 평균 deep-budget을 쓴다.
test target으로 route를 고르지 않는다.

## GPU 개방문

25% deep-budget에서 다음을 모두 만족해야 한다.

1. full-deep 이득의 50% 이상 유지
2. TRUE가 SHUFFLE·TOKEN·FREQ를 각각 `0.05 BPC` 이상 이김
3. finite, train/cal/test 분리, frame multiset, route-budget 감사 통과

실패하면 종성길이 기반 adaptive-depth/width/MoE를 만들지 않는다. 통과할 때만
raw GLIM 입력과 bit-native 상태를 쓰는 가변연산 몸체를 설계한다.

