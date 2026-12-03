# GLIM4-01 Word-Type Path Joint 사전설계

10M joint-logit은 base 대비 `0.109077 BPC`를 얻었지만 length-matched control이 더 크게
개선되어 GLIM ownership이 `0.051927`뿐이었다. 반복 출현한 동일 단어의 exact path를
세는 generic lexicon memory가 GLIM 구조공유를 덮은 것으로 판정한다.

새 후보는 order64 base는 모든 10M 출현으로 그대로 학습하되 word trie에는 각
`(word bit path + 바로 뒤 경계문자)` type을 정확히 한 번만 넣는다. 단어 빈도와 repeated
exact-path 이득을 제거하고, 서로 다른 단어형 사이에서 공유되는 canonical GLIM bit prefix만
남긴다. 결합은 검증된 exact legal joint-logit residual이다.

- TRUE와 per-character length-matched control의 segment 목록, code length, 최대 trie 용량은 동일하다.
- alpha는 far-held-out 앞 100K exact 512 positions에서만 고르고 다음 200K 1,024 positions로 판정한다.
- 10M gate는 gain `>=0.10`, ownership `>=0.10`, OOV sample 64개 이상이면 OOV ownership
  `>=0.10`, normalization `<=1e-9`, trie `<=512 MiB`, hash load/drop과 finite 계약 유지.
- 통과해야 40M으로 간다. 실패하면 type-normalized exact-prefix 축을 닫는다.

