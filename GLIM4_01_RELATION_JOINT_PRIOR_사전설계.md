# GLIM4-01 Relation Joint Prior 사전설계

CHO3/JUNG4 절대주소는 10M에서 ownership `0.115127`은 남겼지만 gain `-0.011646`으로
실패했다. 같은 부분모양의 뒤에 같은 글자가 온다는 가정은 약했다. 다음 후보는 주소가
아니라 인접 글자 사이의 GLIM bit 변환 자체를 재사용한다.

각 Hangul을 padding 없는 실행 code에서 복원한 fixed GLIM58
`[cho21|jung14|jong23]`로 두고, 단어 안 인접 글자의 FULL58 XOR 및 초·중·종 XOR를 센다.
서로 다른 이전 GLIM field 두 개 이상에서 재사용된 relation만 완성 legal codeword의
joint logit을 올린다. exact bigram 한 쌍만 외우는 relation은 차단한다.

- FULL, FIELDS, BOTH 각각 weight `[0.03125,0.0625,0.125,0.25]`와 base: 고정 13후보.
- relation table `2^23`, exact 8-probe; count와 first-source/multi-source flag 저장.
- far-held-out 앞 100K exact 512 positions에서 선택, 다음 200K 1,024 positions 판정.
- TRUE와 per-character length-matched control은 같은 GLIM58 멀티셋, table, 후보를 쓴다.
- 10M gate: gain/ownership 각각 `>=0.10`; OOV sample 64개 이상이면 OOV ownership
  `>=0.10`; normalization `<=1e-9`; table load `<0.85`, drop `<0.10`, bytes `<=512 MiB`,
  base hash/finite 계약 유지. 통과해야 40M으로 간다.

