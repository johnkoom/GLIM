# GLIM3-657 Selective OOV Composition Router Oracle 사전설계

648은 평균 alpha 하나로 4배 3/3 통과했지만 occurrence별 TRUE gain 양성률은 약
절반이었다. target-free 선택기가 벌 여지가 실제 있는지 target-open oracle 상한부터
잰다. 상한이 없으면 라우터를 만들지 않는다.

- 648 seed 648101의 cache·10M·schedule·positions·table을 SHA까지 동일하게 재현.
- global alpha는 calibration 문자에서만 고른 기존 648 값.
- oracle은 test target loss를 본 뒤 occurrence마다 alpha를 고르는 **배포 불가 상한**.
- TRUE/TOKEN/SHUFFLE 모두 같은 oracle 자유도를 받는다.

각 generic/ㅋ에서 TRUE oracle이 global TRUE보다 `+0.05 BPC` 이상이고 paired CI가
양수이며, oracle gain도 TOKEN/SHUFFLE보다 `+0.03` 이상일 때만 target-free router
설계를 연다. 아니면 648 global scalar를 최종형으로 유지한다.
