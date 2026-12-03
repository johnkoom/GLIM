# GLIM4-01 Word Path Joint 표준대조 감사 사전설계

10M occurrence word-path joint는 TRUE base 대비 `0.109077 BPC`를 개선했지만 추가로 둔
per-character length-matched control에는 `0.051927` 차이여서 보류했다. 활성 목표의 정식
대조군은 기존 713 계약의 빈도대 SHUFFLE와 전역 TOKEN이며, 이 둘에 대한 같은 저장량·
조회량 검증은 아직 하지 않았다. length-matched 실패를 숨기거나 승격조건에서 지우지 않고,
정식 대조 계약을 별도로 판정한다.

- TRUE/SHUFFLE/TOKEN 모두 order64 table `2^25`, trie node cap `5*train_chars+1`,
  exact legal grammar, alpha grid와 calibration/test positions가 동일하다.
- SHUFFLE은 frequency 8-bin 안에서 codeword pair를 재배정하고 TOKEN은 전역 재배정한다.
- 10M gate: TRUE gain `>=0.10`; SHUFFLE-TRUE와 TOKEN-TRUE 각각 `>=0.10`;
  OOV sample 64개 이상이면 두 OOV margin도 `>=0.10`; normalization `<=1e-9`;
  overflow 0; 각 실제 trie `<=512 MiB`; allocated bytes 동일; hash/finite 계약 유지.
- 통과해도 length-matched 약점은 주장 경계로 남긴다. 통과해야만 40M 정식 재검증으로 간다.

