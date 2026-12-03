# GLIM3-661 Hierarchical Contextual Partial-Key Ledger 사전설계

660은 부분키 successor 분포가 절대 BPC를 낮췄지만 SHUFFLE도 같은 이득을 얻었다.
661은 키를 `(remapped context suffix, GLIM component block)`으로 확장하고, 길이 3부터
0까지 가장 긴 관측 키로 자동 backoff한다.

사전 overlap 계측에서 calibration→test 공유율은 order 0/1/2/3 기준:

- generic TRUE `0.798/0.384/0.145/0.025`, SHUFFLE `0.744/0.420/0.155/0.020`.
- ㅋ TRUE `0.990/0.648/0.417/0.159`, SHUFFLE `0.860/0.428/0.145/0.050`.
- TOKEN은 전 order `0`.

ㅋ에서 실제 자모 부분키는 긴 문맥과 결합해도 랜덤 셔플보다 훨씬 더 공유된다. 장부 값은
next-token count이고 body와 최종 joint probability에서만 섞는다. calibration 문자를
train/tune으로 나눠 min-count·Dirichlet beta·mix를 고르고, 전체 calibration으로 다시
만든 장부를 test 전에 동결한다. test target·외부 모델/weight/embedding/teacher 금지.

generic/ㅋ 각각 TRUE `+0.05 BPC`, CI95 lower > 0, TOKEN/SHUFFLE 대비 `+0.03`,
CI95 lower > 0일 때만 4배·3시드를 연다.

