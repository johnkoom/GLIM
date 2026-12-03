# GLIM4-01 Dual-Measure Word Path 사전설계

10M occurrence-count joint path는 gain `0.109077`이나 ownership `0.051927`, type-count
joint path는 ownership `0.096264`와 OOV ownership `0.168091`이나 gain `0.060375`였다.
같은 GLIM path topology에서 출현빈도는 성능을, 단어형 1표는 구조공유를 담당한다.

새 후보는 하나의 raw GLIM word-path trie에 두 카운터를 병렬 유지한다.

- occurrence lane: 모든 출현을 세어 흔한 언어 연결을 보존한다.
- type lane: 각 `(word + 경계문자)` type을 한 번만 세어 반복 암기 없이 구조공유를 보존한다.
- 완성 legal GLIM codeword logit에 두 lane의 likelihood-ratio residual을 더한다.

두 weight는 far-held-out calibration exact 512 positions에서 각각
`[0, 0.125, 0.25, 0.5]`의 16개 고정 조합 중 고른다. test는 다음 200K의 1,024 positions다.
TRUE와 length-matched control은 동일 조합, 동일 topology 용량, 동일 평가를 쓴다.

10M gate는 gain/ownership 각각 `>=0.10`, OOV sample 64개 이상이면 OOV ownership
`>=0.10`, normalization `<=1e-9`, missing path/overflow 0, actual dual trie `<=512 MiB`,
hash load/drop과 finite 계약 유지다. 통과해야 40M으로 간다.

