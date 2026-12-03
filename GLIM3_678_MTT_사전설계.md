# GLIM3-678 Multiplicative Triadic Tail 사전설계

- 677이 고른 train mass 0.95 고정, 40M·1200step, 새 seed/final windows.
- 기존 additive head와 rank8 multiplicative head를 같은 run에서 paired 비교.
- `J|C`: hidden query와 C rank-vector 곱, `T|CJ`: hidden query와 CJ rank-vector 곱.
- BASE/ADDITIVE/TRUE/TOKEN/SHUFFLE total params 모두 336,896.
- TRUE/TOKEN/SHUFFLE body·초기값·parameter 동일, tail map만 다름.
- utility `+0.09455`, additive 대비 `+0.02`, TOKEN/SHUFFLE `+0.015`, 모두 CI+ 요구.
- step0 uniform, train-only head, tuple multiset, finite, 외부모델 0 감사.

## 봉인 고정

- code SHA256: `d68479e182793b3c8399ed4db6007ba53801289926db7871f0a737983a5316c6`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- smoke: 전 팔 params `336,896`, multiplicative identity error `0`
- rank8 params `4,760`, TRUE padding `96`, step0 arm error `9.5367e-7`, finite
