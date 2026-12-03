# GLIM3-645 CJT Product Router 판정

- 판정: **GLIM OWNERSHIP PASS / LOSSLESS ROUTING FAIL**
- K128 후보: 141/2,561 (`5.51%`, 이론 row 계산 `18.16x` 감소)
- TRUE gold recall: `0.81909`
- TRUE dense top1 retention: `0.95422`
- SHUFFLE gold recall: `0.71619`
- GLIM 소유권: **`+0.10291`**

초·중·종 실제 구조는 후보 라우팅을 크게 개선했다. 그러나 독립 marginal 곱은
성분 조건의존을 버려 gold 98%, dense top1 99.5% 보존 문턱을 넘지 못했다.

K 확대나 문턱 완화로 645를 승격하지 않는다. 다음 허용 실험은 같은 K/후보율에서
`P(J|h,C)`, `P(T|h,C,J)` 상호작용을 갖는 조건부 삼항 router 한 판뿐이다.

근거: `GLIM3_645_CJT_PRODUCT_ROUTER_20260823.json`.
