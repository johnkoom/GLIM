# GLIM4-01 Word Path Residual Scale 사전설계

100K와 1M 독립구간에서 word-path residual이 exact projected BPC를 각각 `0.296410`,
`0.264214` 개선했다. 독립 1M의 length-matched ownership은 전체 `0.138479`, OOV
`0.250819`였다.

10M부터는 frozen 100M cache와 far-held-out validation을 사용한다. validation 앞 100K는
alpha calibration, 다음 200K는 exact test로 고정한다. word trie 작업 메모리는 학습 문자당
최대 5노드로 제한하고 초과 시 실패한다. 최초 기계 스모크에서 TRUE는 3.9887노드/글자로
4노드 상한을 지켰지만 length-matched 대조군만 2,007노드 초과했다. 성능값을 보기 전에 발견한
용량 사전검사이므로 양쪽에 동일하게 5노드/글자를 배정하고, 실제 사용량 512 MiB gate는 유지한다.

- 10M table `2^25`, exact sample 1,024.
- gate: base 대비 `>=0.10 BPC`, length-matched control 대비 `>=0.10 BPC`, 정규화 오차
  `<=1e-9`, trie overflow 0, incremental trie 배열 `<=512 MiB`.
- OOV sample이 64개 이상이면 OOV ownership도 `>=0.10`; 미만이면 참고값으로만 둔다.
- 통과해야 40M으로 진행한다. 100M과 GLIM4-02는 아직 금지한다.
