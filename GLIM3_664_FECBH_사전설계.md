# GLIM3-664 Family/Exposure-Calibrated Body Handoff 사전설계

663은 generic에서 전 게이트를 통과했지만 ㅋ exposure 0/1–3의 TRUE body가 TOKEN보다
`-0.31559/-0.18465 BPC`여서 전체 승격에 실패했다. 664는 calibration에서만
family(generic/ㅋ) × exposure(0, 1–3, 4+)별 alpha를 고정한다.

- ledger-train 문자에서 TRUE/TOKEN/SHUFFLE 각 팔의 stratum alpha를 동일 자유도로 선택.
- ledger-tune 문자에서 정책 body를 사용해 shared exact-memory min-count·beta·mix를 공동 선택.
- test 전 전체 calibration으로 stratum alpha를 다시 고정하며 test target은 사용하지 않음.
- 663과 동일하게 exact-memory probability·handoff policy는 세 팔 완전 공통.
- test는 시간순 `predict -> score -> observe -> update`, unmatched면 memory mix 0.

generic/ㅋ 각각 TRUE body 대비 `+0.50 BPC`, TOKEN/SHUFFLE combined 대비 `+0.03`
paired CI 양수여야 한다. 추가로 generic은 663보다 `0.01` 넘게 악화 금지, ㅋ는 663보다
`0.02` 이상 개선해야 4배·3시드를 연다.

