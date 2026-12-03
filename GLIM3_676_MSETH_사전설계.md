# GLIM3-676 Mass-Split Exact/Triadic Hybrid 사전설계

훈련 빈도만으로 누적 90% 질량의 token을 exact branch에 남기고 나머지 Hangul만
`C→J|C→T|CJ`로 보낸다. tail non-Hangul은 별도 exact branch다.

- BASE: D64 2-layer dense LM.
- TRUE/TOKEN/SHUFFLE: 동일 D64 5-layer hybrid + 예산 잔여 adapter.
- 총 parameter 정확히 동일, hybrid padding 129개 미만.
- head 선택은 train frequency만 사용; validation/target loss 미사용.
- tail 내부에서만 frequency-bin SHUFFLE하여 TRUE와 tuple multiset을 정확히 보존.
- branch descendant-count bias로 step0 모든 active token probability `1/V`.
- full heldout `+0.03/+0.015/+0.015`, CI 양수 gate. 1x 통과 전 확대 금지.

## 봉인 고정

- code SHA256: `ad76fcfa9acd58e71dd0cda821d85425112639bee77ebb867be05a5f2d5814c1`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- smoke: total params `336,896`, padding `83`, step0 arm error `9.5367e-7`, finite
