# GLIM4-02 비트 사냥 목표

글림 58비트만 쓴다. 초중종 아이디 표 없음. 임베딩 없음. 4-01 64비트 통째 키는 안 키운다.

끝날 때까지 가설을 바꿔 같은 시험지에 올린다.

- 자료: `glim_61_corpus_cache_50m.npz` 앞 400k 학습, val 25k
- TRUE 문자 BPC가 unigram보다 **0.05 이상** 좋음
- TRUE가 SHUFFLE(글림코드 빈도대 재배정)·TOKEN(어휘번호 58비트)보다 좋음
- 표 64MB 이하

나온 가설만 남기고, 죽은 가설은 키우지 않는다.

## 결과 (2026-09-03)

`PASS_GLIM4_02_BIT_HUNT__xor8_hill`. 판정은 `GLIM4_02_GLIM_BIT_HUNT_판정.md`.
400k/25k TRUE 5.7752 / SHUF 5.8094 / TOK 5.8410. 이 접기는 키우지 않는다.

