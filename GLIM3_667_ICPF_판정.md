# GLIM3-667 Irreducible Compositional Prior Floor 1x 판정

- 결과: `IRREDUCIBLE_PRIOR_FLOOR_1X_PASS`; 4배·3시드 허용.
- 기존/666/새 cal-dev-final 문자 overlap 전부 `0`; final 54자 최초 평가.
- TRUE body `6.98205`, combined `4.13668 BPC`; 개선 `+2.84537`, CI `[2.67364, 3.02092]`.
- TRUE combined는 TOKEN보다 `+0.06241` (CI `[0.03959, 0.08618]`), SHUFFLE보다 `+0.05467` (CI `[0.03063, 0.07771]`).
- 사전 게이트 5개 전부 통과. exact memory 확률 상한 0.60, GLIM body 확률 바닥 0.40.
- 다음: 같은 봉인 문자 split, 40M pool·1200 steps에서 seeds 667101/102/103 재현성 시험.

Claim boundary: OOV 입력 다음 known-character 예측 한정이며 아직 full-LM 승격 주장이 아니다.
