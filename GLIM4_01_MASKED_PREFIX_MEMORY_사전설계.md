# GLIM4-01 Masked Prefix Memory 사전설계

FULL/field XOR relation은 10M에서 ownership `0.116169`이나 gain `0.003125`로 끝났다.
GLIM 변환의 재사용만으로는 언어 연결을 만들지 못했다. 반대로 exact word path는 언어
연결은 강하지만 첫 다른 bit에서 끊겨 control의 단어암기가 더 강했다.

새 후보는 word type마다 세 개의 GLIM 부분경로를 만든다. 매 글자의
`초+중`, `중+종`, `초+종` raw fixed-field bits 중 하나만 이어 만든 word-prefix 주소다.
주소에서 빠진 한 성분이 달라도 같은 경로를 계속 타므로 exact word와 달리 부분구조로
OOV 단어를 연결한다. 각 `(word+경계)` type은 한 번만 세고, 동일 부분주소에서 같은
완성 GLIM codeword가 2회 이상 관측됐을 때만 base joint probability 대비 양의
conditional likelihood residual을 준다.

- CJ, JJ, CO, ALL 각각 weight `[0.25,0.5,1.0]`와 base: 고정 13후보.
- prefix는 raw field chunks의 64bit rolling Boolean hash이며 상위 2bit lane tag를 둔다.
- pair table `2^23`, context table `2^21`, exact keys와 8-probe.
- far-held-out 앞 100K exact 512 positions에서 선택, 다음 200K 1,024 positions 판정.
- TRUE와 per-character length-matched control은 같은 word types, GLIM field 멀티셋,
  table/후보/조회량을 쓴다.
- 10M gate: gain/ownership 각각 `>=0.10`; OOV sample 64개 이상이면 OOV ownership
  `>=0.10`; normalization `<=1e-9`; load `<0.85`, drop `<0.10`, bytes `<=512 MiB`,
  base hash/finite 계약 유지. 통과해야 40M으로 간다.

