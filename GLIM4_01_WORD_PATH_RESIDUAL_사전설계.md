# GLIM4-01 Word Path Residual 사전설계

100K length-matched 감사에서 TRUE raw word-path는 OOV BPC `18.194239`, 같은 문자별 길이를
고정한 control은 `18.573963`으로 TRUE가 `0.379725 BPC` 앞섰다. OOV trie read도
`0.497998 vs 0.483306`이었다.

이번 판은 order64 executable bitflow를 바닥으로 그대로 유지한다. 단어 경계부터 현재까지
관측된 raw GLIM prefix가 word trie에 남아 있을 때만 trie의 다음 0/1 횟수를 base 확률에
support 기반으로 섞는다. 새 연속 접미사 표나 벡터 몸통은 만들지 않는다.

- alpha는 train 뒤 calibration raw-bit BPC에서 고정 grid로 선택한다.
- test는 합법 11,185 GLIM codeword 전체를 정확 정규화한다.
- TRUE와 per-character length-matched control은 같은 order64 표 크기, trie 규칙, alpha 자유도,
  sample 위치를 사용한다.
- gate: TRUE exact projected BPC가 자신의 order64 base보다 `>=0.10`, matched control보다
  `>=0.10`; OOV에서도 두 조건을 통과하고 정규화 오차 `<=1e-9`.
- 통과해야만 1M/10M으로 규모를 늘린다. GLIM4-02 승격은 금지한다.
