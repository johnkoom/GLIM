# GLIM3-677 Calibrated Mass Frontier 사전설계

- 40M·1200step, 후보 exact head train-mass `0.80/0.90/0.95`.
- 한 BASE와 후보별 TRUE/TOKEN/SHUFFLE를 동일 schedule로 학습.
- 후보마다 total params 336,896, TRUE/TOKEN/SHUFFLE 초기값·body 동일.
- cal 128창에서 utility CI+ 및 TOKEN/SHUFFLE `+0.015` CI+ 후보 중 TRUE BPC 최저 선택.
- 선택 뒤 미접촉 final 256창에서 선택 후보만 최초 평가.
- final utility `+0.09455` CI+, TOKEN/SHUFFLE `+0.015` CI+를 모두 요구.
- 후보 head는 train frequency만 사용, tail SHUFFLE tuple multiset 보존.
- 외부 pretrained model/weight/embedding/teacher 없음.

## 봉인 고정

- code SHA256: `6c1984b3bd7a4d493ce7853a69d494b8fba5f3c13c733b686224719236b03d6e`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- smoke: 10개 모델 전부 params `336,896`, candidate identity error `0`
- smoke step0 max arm error `9.5367e-7`, cal/final overlap `0`, finite
