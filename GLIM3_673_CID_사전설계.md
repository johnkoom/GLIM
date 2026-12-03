# GLIM3-673 Compositional Identity Dropout 사전설계

학습 중 한글 입력 occurrence의 20%에서 token embedding을 제거한다. 그 순간에만
GLIM58 선형 projection으로 입력을 복구하며, 비드롭 학습과 모든 평가는 token embedding만
사용한다. 강한 joint body/head에 구조잔차를 상시 주입하지 않는다.

- CLEAN: 무드롭, 구조 0
- DROP: 같은 드롭, 구조 0
- TRUE/TOKEN/SHUFFLE: 같은 드롭 mask, 각 주소로 복구
- 전 팔 동일 파라미터·초기값·schedule; projection step0 0
- full heldout BPC에서 CLEAN `+0.03`, DROP/TOKEN/SHUFFLE 각 `+0.015`와 CI 양수를 모두 요구
- 1x 통과 전 확대·3시드 금지

## 봉인 고정

- code SHA256: `00727d9176005d64c23d6da8b7d23dbba5acaf43d8e0d6ea6b183923973e3e89`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- technical smoke: 동일 params, step0 error `0`, finite, shared mask, eval 구조경로 OFF
