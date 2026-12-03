# GLIM3-679 Scale-Transferred Multiplicative Tail 사전설계

- 678 mass0.95/rank8 알고리즘 고정, 40M·1200step.
- BASE D96 4 layers, hybrid D96 6 layers + budget adapter.
- BASE/ADDITIVE/TRUE/TOKEN/SHUFFLE 총 parameter 정확히 동일(약 0.8M).
- utility는 678 평균 `+0.10274`의 50% `+0.05137`와 CI+ 요구.
- additive/TOKEN/SHUFFLE 각 `+0.015`와 CI+ 요구.
- 1 seed 전 게이트 통과 때만 추가 2 seeds.
- step0 uniform, train-only head, tail tuple multiset, finite, 외부모델 0 감사.

## 봉인 고정

- code SHA256: `4a758a4a48d337e9726974965ccf646211457691359a5f40212fb3ab0f873cf6`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- smoke: 전 팔 params `802,752`, identity error `0`, TRUE padding `78`
- smoke step0 arm error `9.5367e-7`, finite
