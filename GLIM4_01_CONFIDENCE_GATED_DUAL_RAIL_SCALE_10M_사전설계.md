# GLIM4-01 confidence-gated dual-rail 10M 사전설계

- 독립 1M 재현을 통과한 구조와 confidence `0.5` 라우터를 그대로 잠근다.
- 규모: exact/base 장부 5M 글자, rail 법칙 학습 5M 글자, 균등 선택 예제 400K, order64 table `2^25`, trie cap `25,000,001` nodes.
- 시험지: calibration `val[200,000:212,500]`, test `val[212,500:262,500]`. TRUE / SHUFFLE / TOKEN 모두 동일하다.
- 통과: TRUE 총 개선 >= 0.20 BPC, exact 고유 >= 0.10, canonical fallback 고유 >= 0.03, 두 rail shuffle 95% CI > 0, SHUFFLE/TOKEN 마진 >= 0.10, base drop < 0.01, trie overflow 0, finite.
- 실패 시 이 10M 판은 KILL하고 40M로 올리지 않는다. 결과를 본 뒤 문턱이나 라우팅을 고치지 않는다.

