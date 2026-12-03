# GLIM4-01 Word Path Joint 40M 사전설계

10M 표준대조 감사에서 TRUE `3.943141→3.834064`로 `+0.109077 BPC`, SHUFFLE-TRUE
`+0.101504`, TOKEN-TRUE `+0.106817`, OOV margin `+0.110743/+0.166122`를 통과했다.

40M은 같은 far-held-out calibration 100K/test 200K와 exact 512/1,024 positions,
같은 alpha grid를 유지한다. order64 table만 기존 40M 계약인 `2^26`으로 올린다.
trie allocation cap은 세 arm 모두 `40,000,001` nodes로 동일하다. 실제 512 MiB gate는
33,554,432 nodes라서 cap overflow가 나면 어차피 효율 gate도 실패한다.

- gate: TRUE gain `>=0.10`, SHUFFLE/TOKEN margin 각각 `>=0.10`.
- OOV sample 64개 이상이면 두 OOV margin도 `>=0.10`.
- normalization `<=1e-9`, overflow 0, 각 실제 trie `<=512 MiB`, allocated bytes 동일.
- base hash load `<0.85`, drop `<0.10`, pair multiset/finite 계약 유지.
- length-matched 10M margin `0.051927` 실패는 계속 주장 경계로 남긴다.
- 통과해야만 100M 확인을 설계한다. 실패하면 100M 금지다.

