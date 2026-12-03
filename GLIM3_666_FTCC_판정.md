# GLIM3-666 Fresh Three-Way Consolidation 판정

- 결과: `FRESH_THREE_WAY_FAIL`; 4배·3시드 금지.
- 완전 신규 cal/dev/final 문자 `54/54/54`, 기존 holdout 및 상호 overlap `0`.
- TRUE body `7.29545`, combined `4.09491 BPC`; 개선 `+3.20054`, CI `[3.07988, 3.32760]`.
- combined TRUE는 TOKEN보다 `+0.01963`, SHUFFLE보다 `+0.02528 BPC`; 두 CI는 양수지만 사전 승격선 `+0.03` 미달.
- 노출 0회 TRUE 우위는 TOKEN/SHUFFLE `+0.24023/+0.29992`, 1~3회는 `+0.12549/+0.11882`, 4회 이상은 `+0.01220/+0.01761`.
- 해석: GLIM 조각 prior는 새 문자에서도 재현됐지만, 고노출 exact-ID memory가 성능과 함께 GLIM 고유 차이를 희석했다.
- 다음: exact memory 비중 상한을 두어 조각 prior를 소거하지 않는 독립 신규 문자 시험만 허용.

Claim boundary: OOV 입력 다음 known-character 예측 한정이며 full-LM 승격 주장이 아니다.
