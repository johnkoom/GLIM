# GLIM3-675 Budget-Reallocated Triadic LM 사전설계

674에서 TRUE가 TOKEN/SHUFFLE를 크게 이겼지만 dense BASE보다 `0.505 BPC` 나빴다.
factor 팔이 대조 계약 때문에 보유한 미사용 dense embedding/head 예산을 제거하고 몸통으로 쓴다.

- BASE: D64, 2 layers, exact embedding+dense head.
- TRUE/TOKEN/SHUFFLE: D64, 6 layers, width150 residual adapter, triadic input/output.
- 전 팔 총 parameter 정확히 동일; factor 팔 padding은 100개 미만만 허용.
- 동일 schedule·tokens·optimizer·step0 uniform probability.
- TRUE/TOKEN/SHUFFLE는 body/초기값/parameter가 완전히 동일하고 map만 다르다.
- 674와 같은 full heldout `+0.03/+0.015/+0.015` gate.
- 1x 통과 전 3시드·4배 금지.

## 봉인 고정

- code SHA256: `7a299dc3618cc647b0ea4c95e41a649b4283f1059a476c1c0dce4d8b545ea67c`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- total params: 전 팔 `336,896`; factor useful `336,809`, padding `87`
- smoke step0 max arm error `9.5367e-7`, finite, factor identity error `0`
