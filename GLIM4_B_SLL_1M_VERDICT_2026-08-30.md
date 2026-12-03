# GLIM4-B/SLL 1M 판정

날짜: 2026-08-30  
판정: `KILL_GLIM4_B_SLL_1M`

## 핵심 결과

| arm | exact LCC BPC | 구조학습기 BPC | SLL BPC |
|---|---:|---:|---:|
| TRUE | 5.084151 | 6.108953 | 5.084151 |
| SHUFFLE | 5.224126 | 6.182245 | 5.224126 |
| TOKEN | 5.188636 | 6.158950 | 5.204194 |

- TRUE best parent 대비 SLL: `+7.5e-19 BPC`; 실질 이득 `0`.
- SHUFFLE SLL - TRUE SLL: `+0.139975`, CI95 `[+0.099549,+0.179933]`.
- TOKEN SLL - TRUE SLL: `+0.120043`, CI95 `[+0.077740,+0.161047]`.
- TRUE의 다섯 support bin은 calibration 뒤 LCC weight가 모두 `1.0`이었다.
- 구조학습기는 장부 miss 2,388/8,192개에서도 선택되지 않았다.

## 공학 결과

- 고정 구조학습기+evidence: `1,892,128 bytes`.
- TRUE exact 장부: `35,694,345 bytes`.
- 총상태: `37,586,473 bytes`, 장부 대비 `1.05301x` — 저장 gate 통과.
- grammar, 601-state normalization, mmap array SHA, 기존 1,024 score 재현은 모두 통과.
- 실행시간: `419.70 seconds`, CPU only.

## 판정 이유

글림 구조 기반 고정학습기와 exact 장부를 안전하게 결합하는 공학은 성립했다. 그러나 이
1-step C/J/T 조건법칙은 exact 장부의 order20 fallback보다도 약해 TRUE에서 단 한 support 구간도
맡지 못했다. 따라서 결합이 예측함수를 개선하지 않았고 primary synergy gate를 실패했다.

TRUE exact 장부가 큰 test 표본에서 SHUFFLE/TOKEN을 안정적으로 이긴 사실은 별도 양성 증거다.
이는 SLL의 성공이 아니며, 실패한 A/ELCC 1M 판정을 사후 변경하지 않는다.

## 봉인

- SLL의 lag, conditional table, KT prior, support bin, mixture rule을 바꾼 인접 재시험 금지.
- SLL 10M/50M 실행 금지.
- hidden feedback, residual logit addition, partial-address ledger로 우회 금지.
- 다음 후보는 구조학습기가 exact 장부와 같은 예측을 단순 보조하는 형식이 아니어야 한다.

## 무결성

- code SHA-256: `f572af8327fe2bf7678bef0c153c2652a10a43564fe17b2116afb9e23a91306a`
- prereg SHA-256: `4caa0dd1bcf41170279237c600eac259a32fc9aef320126347d3123c3828e834`
- state SHA-256: `8ea5bc4ed32043992a35c92c16f29b08cb2b671f592f0f9070d99164c14cf2e8`
- result SHA-256: `d6873835d65ad81e2a6e48247d75fd0b6df63e229f5ff12935c793568b2cbe77`

