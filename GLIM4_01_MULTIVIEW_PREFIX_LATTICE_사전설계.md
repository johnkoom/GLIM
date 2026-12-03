# GLIM4-01 Multiview Prefix Lattice 사전설계

10M type-normalized exact word path는 gain `0.060375`, ownership `0.096264`, masked
partial word paths는 gain `0.055960`, ownership `0.094011`이었다. 둘은 같은 단어를
다른 해상도로 읽는다. exact path는 정확한 앞부분을, 초+중/중+종/초+종 path는 한 성분이
달라진 OOV 앞부분을 읽는다.

새 후보는 각 `(word+경계)` type을 한 번만 넣은 네 해상도 prefix lattice다.
exact raw-bit trie의 likelihood-ratio와 세 masked-prefix conditional residual을 완성
legal GLIM codeword logit에서 동시에 합친다. 반복 단어 빈도나 token vector는 없다.

- exact weight와 masked-sum weight는 각각 `[0,0.125,0.25,0.5]`, 고정 16조합.
- far-held-out 앞 100K exact 512 positions에서 선택, 다음 200K 1,024 positions 판정.
- TRUE와 per-character length-matched control은 같은 word types, code length, table,
  조합과 조회계약을 쓴다.
- 10M gate: gain/ownership 각각 `>=0.10`; OOV sample 64개 이상이면 OOV ownership
  `>=0.10`; normalization `<=1e-9`; overflow 0; actual lattice `<=512 MiB`;
  masked table load/drop과 base hash/finite 계약 유지. 통과해야 40M으로 간다.

