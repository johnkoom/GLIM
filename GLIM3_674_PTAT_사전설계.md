# GLIM3-674 Parallel Triadic Autoregressive Token 사전설계

한 글자를 4개 시퀀스로 늘리지 않고 한 temporal step 안에서 확률만
`TYPE -> C -> J|C -> T|C,J`로 정확히 분해한다. 입력도 C/J/T 합성 embedding을 쓴다.

- BASE: exact token embedding + dense softmax
- TRUE/TOKEN/SHUFFLE: 동일 body와 parameter, 각 component map의 exact hierarchical softmax
- 모든 팔은 dense/factor path를 함께 보유해 parameter 수가 같고 미사용 path만 다르다.
- descendant-count 고정 bias로 step0 모든 active token 확률을 정확히 `1/V`로 맞춘다.
- 시퀀스 길이 증가 0, active vocabulary 확률합 1, 외부 모델/weight/teacher 0.
- full heldout BPC에서 BASE `+0.03`, TOKEN/SHUFFLE 각 `+0.015`, CI 양수 요구.
- 1x 통과 전 3시드·4배 금지.

## 봉인 고정

- code SHA256: `ef7c02e43822719c5aa2663d5b472bfa51fae8f78e2af0e28a3ac63b2916ed04`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- smoke: params 349,203 동일, step0 max arm error `9.5367e-7`, finite
- active support: Hangul 1,804 + other 13; 모든 factor arm exact 1,804 triples
