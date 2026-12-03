# GLIM4-01 dual-rail bitpath memory — 사전설계

## 구조

한 레일로 둘 다 하려던 걸 분리한다.

1. **Exact rail**: 경계 뒤 GLIM 실행비트 경로를 trie로 그대로 기억한다. 단어/어절의 정확한 연결을 담당한다.
2. **Canonical rail**: 초·중·종 부분주소와 64글자 successor 유도로 처음 보는 조합의 구조적 유사성을 담당한다.
3. semantic phase Boolean forest가 두 레일을 현재 bit에서만 합친다.

글자 ID·token embedding·attention은 없고, 두 레일 모두 GLIM bit path의 child lookup, mask, equality, integer count만 쓴다.

## 봉인 시험

- base+exact trie 500K, dual-rail phase 학습 500K.
- exact trie cap `5×500K+1` nodes.
- phase 학습 200K, calibration `[1.25M:1.2625M]`, test `[1.2625M:1.3125M]` 50K.
- full / exact-only / canonical-only를 같은 test에서 따로 학습·비교한다.
- TRUE/SHUFFLE/TOKEN 동일 용량.

## 통과문

TRUE full이 base보다 ≥0.30 BPC, exact-only보다 ≥0.05, canonical-only보다 ≥0.05 개선해야 한다. 두 레일 각각 phase-shuffle CI>0, SHUFFLE/TOKEN 최종 격차 각각 ≥0.10, trie overflow 0, finite도 모두 필요하다.
