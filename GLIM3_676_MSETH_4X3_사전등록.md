# GLIM3-676 MSETH 4x 3-seed 사전등록

- 코드 고정 SHA256: `ad76fcfa9acd58e71dd0cda821d85425112639bee77ebb867be05a5f2d5814c1`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- seeds: `676101`, `676102`, `676103`
- 각 `train_chars=40,000,000`, `steps=1,200`, batch16, seq64, D64.
- 각 seed에서 BASE-TRUE CI 하한 양수, TOKEN/SHUFFLE-TRUE `>=+0.015`와 CI 하한 양수.
- 3-seed 평균 BASE-TRUE는 1x `+0.18910`의 50%인 `+0.09455 BPC` 이상.
- params/step0/finite/map multiset/head train-only 감사 유지.
- 하나라도 실패하면 초고성능 승격 금지.
