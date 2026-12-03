# GLIM4-01 Word Path Joint-Logit 사전설계

10M word-path probability mixture는 OOV gain `0.211105`, OOV GLIM ownership
`0.134870`을 보였지만 전체 gain `0.019773`, ownership `0.066208`로 실패했다.
원인은 bit마다 확률을 섞은 뒤 legal grammar를 정규화하여 word-path 증거가 완성 글자
후보의 상대점수로 보존되지 않은 것이다.

새 후보는 같은 order64 base와 같은 word raw-bit trie를 동결한다. 각 합법 GLIM codeword를
끝까지 실행하며 `confidence * log2(path_bit_probability/base_bit_probability)`를 누적하고,
완성 codeword의 base joint logit에 alpha배 잔차로 더한 뒤 11,185개 합법 codeword 위에서
정확 정규화한다. embedding, token vector, attention, 외부 모델은 없다.

- alpha는 far-held-out validation 앞 100K의 exact 512 positions에서만
  `[0, 0.125, 0.25, 0.5, 0.75, 1]` 중 고른다.
- test는 이어지는 200K의 고정 1,024 positions다.
- TRUE와 per-character length-matched control은 같은 table, node cap, alpha grid를 쓴다.
- 10M gate: base 대비 `>=0.10 BPC`, control 대비 `>=0.10 BPC`, OOV sample 64개 이상이면
  OOV ownership `>=0.10`, normalization error `<=1e-9`, overflow 0,
  TRUE actual trie `<=512 MiB`, hash load `<0.85`, drop `<0.10`.
- 통과해야 40M으로 간다. 실패하면 이 joint-logit 법칙은 닫는다.

