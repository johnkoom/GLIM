# GLIM grammar x suffix predictive automaton 무실행 판정

판정: `KILL_BEFORE_CODE_EXISTING_FAMILY_COMPOSITION`

코드·GPU 실행 없음.

후보 상태 `(minimal grammar state, context suffix)`는 새 기억 원리가 아니다.

- suffix 확률 추정은 691 PPM 및 711 prediction suffix tree/CTW 계열이다.
- GLIM bitstream 실행은 712/713 계열이다.
- 합법 GLIM 언어 정규화는 714가 이미 정확히 수행했다.
- minimal grammar state 결합은 GACTM에서 문법적으로 정확하지만 예측 문맥을 잃어
  token bigram보다 `0.681623 BPC` 나빴다.

suffix를 충분히 늘리면 token context trie로 복귀하고, 줄이면 GACTM의 정보 손실을
반복한다. 따라서 이 product는 기존 엔진들의 합성이지 GLIM 고유의 새 상태변수나
학습법이 아니다. 깊이·backoff·prior를 조정하는 추가 실험은 하지 않는다.

근거:

- `GLIM3_691_EXACT_CONTEXT_ENGINE_사전설계.md`
- `GLIM3_711_RPBT_판정.md`
- `GLIM3_713_GVES_판정.md`
- `GLIM3_714_EGGP_판정.md`
- `GLIM_GACTM_CTW_판정.md`
