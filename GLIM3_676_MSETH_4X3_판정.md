# GLIM3-676 MSETH 4x 3-seed 판정

- 판정: `REPRODUCIBLE_SIGNAL / SCALE_GATE_FAIL`; 초고성능 승격 금지.
- seed676101 utility/TOKEN/SHUFFLE: `+0.04239/+0.08216/+0.07727`.
- seed676102: `+0.04023/+0.08234/+0.07155`.
- seed676103: `+0.03063/+0.05888/+0.06860`.
- 각 seed의 세 CI 하한은 모두 양수이고 params/step0/finite 감사를 통과했다.
- 3-seed 평균 TRUE `5.28359`, utility `+0.03775`, TOKEN/SHUFFLE 소유권
  `+0.07446/+0.07247 BPC`.
- utility 유지율은 1x `+0.18910`의 `19.96%`로 사전 50% 문턱 실패.

전체 LM에서 재현되는 GLIM 구조 신호는 확인됐지만 아직 큰 scaling engine은 아니다.
다음은 train-frequency exact mass 80/90/95%를 calibration에서 선택하고 새 final을 한 번만
평가해 구조 꼬리와 exact 머리의 스케일 균형을 찾는다.

코드 SHA256: `ad76fcfa9acd58e71dd0cda821d85425112639bee77ebb867be05a5f2d5814c1`.
