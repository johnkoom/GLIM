# GLIM3-677 Calibrated Mass Frontier 판정

- 판정: `CALIBRATED_MASS_FRONTIER_FAIL`; 초고성능 승격 금지.
- calibration에서 0.80은 utility 음수, 0.90은 utility CI가 0 포함, 0.95만 eligible.
- 미접촉 final에서 mass0.95: BASE `5.33361`, TRUE `5.27525`.
- utility `+0.05836` CI `[+0.04274,+0.07388]`.
- TOKEN/SHUFFLE 소유권 `+0.04253/+0.04022`, CI 하한 `+0.03229/+0.03022`.
- 소유권은 통과했지만 scale utility `+0.09455` 문턱 실패.
- 10개 모델 params 336,896, step0 `9.54e-7`, cal/final overlap0, finite.

0.95 exact mass를 고정한다. 다음은 tail `J|C`, `T|CJ`가 hidden의 읽기 방향을 바꾸는
저랭크 multiplicative conditional head로 factor 병목을 직접 고친다.

코드 SHA256: `6c1984b3bd7a4d493ce7853a69d494b8fba5f3c13c733b686224719236b03d6e`.
