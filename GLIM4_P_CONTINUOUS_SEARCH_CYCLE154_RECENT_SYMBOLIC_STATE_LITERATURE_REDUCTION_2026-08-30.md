# GLIM4-P 연속탐색 Cycle 154 — 최근 symbolic-state 문헌 환원

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__SYMBOLIC_SURFACE_DEPENDS_ON_DENSE_OR_SUPPLIED_STATE__ACTIVE_SEARCH_CONTINUES`

## 후보 A — LM state에서 symbolic transition 추출

2025 NeSy 논문은 pretrained LM의 dense hidden `h_i`와 next token으로 transition datastore를 만들고,
hidden을 k-means로 cluster해 WFA symbolic state를 만든다.

```text
State: dense LM hidden cluster/WFA state
Write: (h_i,y_i)->(h_(i+1),y_(i+1)) graph append
Compose: WFA transition product
Read: cluster-conditioned successor
Credit: 원 dense LM과 clustering이 선행
```

symbolic state의 원천이 dense pretrained representation이고 transition graph도 corpus datastore다. raw GLIM
address/query birth가 아니라 Cycle89/114의 predictive quotient와 WFA ledger의 후처리다.

근거: https://openreview.net/pdf/4b70bce07070999183430b4c527032d3a23d8030.pdf

## 후보 B — Neurosymbolic Diffusion Models

NeSyDM은 symbol 간 독립가정을 discrete diffusion으로 완화하지만 neural perception과 supplied symbolic
reasoning task를 결합한다. 보고된 실험도 visual path planning과 rule-based driving이다.

```text
State: masked categorical variables plus neural denoiser state
Write/Read: iterative reverse diffusion
Compose: fixed symbol factor graph/constraint가 선행
Credit: denoising objective
LegalOutput: task constraint, GLIM-C 아님
```

symbol discovery·address·query를 raw next-loss에서 만들지 않으며 autoregressive GLIM relation memory도 아니다.
Diffusion step을 늘리면 GLIM4 diffusion scout의 수리판이고, symbolic constraint를 넣으면 외부 schema다.

근거: https://arxiv.org/abs/2505.13138

## 중복으로 세지 않은 후보

`Memory by Design`의 covariance-aware Bayesian Layer는 이미 2026-08-27
`GLIM4_02_UNCERTAINTY_TRANSPORTED_RELATION_FILTER_PRE_EXPERIMENT_REDUCTION_2026-08-27.md`에서
Kalman/RLS/Kronecker state로 환원됐다. 2026 TPN triadic modulation도 Cycle49/122의 tensor·active-dendrite
경계에 이미 포함돼 새 후보로 세지 않았다.

## 여섯 관문 종합

```text
State: dense source, supplied variables, 또는 finite WFA로 환원
Write: corpus graph append나 neural denoising이 소유
Compose: WFA/constraint graph가 선행
Read: dense cluster 또는 supplied factor query
Credit: GLIM literal과 무관
LegalOutput: 별도 GLIM-C를 붙여야 함
```

두 새 문헌 모두 symbolic 표면은 있으나 raw GLIM literal이 관계 state의 인과 피연산자로 남지 않는다.

## 실행 판정

```text
READY_FOR_APPROVAL = NO
CODE = NOT_WRITTEN
CPU_RUN = NOT_RUN
GPU_RUN = NOT_RUN
NO_NEW_HYPOTHESIS = THIS_LITERATURE_BUNDLE
NEXT = NATURAL_FAR_REGRET_OR_NEW_RAW_SYMBOL_BIRTH_EVIDENCE
```
