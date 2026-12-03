# GLIM4-01 Rare-Shared Word Path 사전설계

10M dual-measure path는 gain `0.116574`, OOV ownership `0.174276`을 얻었지만 전체
ownership `0.059423`으로 실패했다. occurrence lane의 exact lexical memory가 control에도
강했고, type lane의 GLIM 구조신호는 전체에 희석됐다.

새 후보는 occurrence lane을 제거한다. 각 word type을 한 번 센 GLIM trie에서 현재
candidate path를 공유하는 word type 수가 `2..T`인 노드만 joint-logit residual을 낸다.
한 type뿐인 exact word 암기와 수백 type이 몰리는 generic prefix를 모두 끄고, 여러 서로
다른 단어형이 작게 공유하는 canonical GLIM bit 조각만 사용한다.

- 고정 후보: `T=[4,16,64,256]`, weight `[0.25,0.5,1.0]`와 base 1개.
- far-held-out 앞 100K exact 512 positions에서 13개 중 선택, 다음 200K 1,024 positions 판정.
- TRUE와 per-character length-matched control은 같은 word types, code lengths, 후보와 용량을 쓴다.
- 10M gate: gain/ownership 각각 `>=0.10`; OOV sample 64개 이상이면 OOV ownership
  `>=0.10`; normalization `<=1e-9`; overflow 0; actual trie `<=512 MiB`; hash/finite 계약 유지.
- 통과해야 40M으로 간다.

