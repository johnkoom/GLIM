# hyp 98 hold1m — near miss

판정: GOAL_NOT_ACHIEVED (소유권만 실패)

## 기울기 — 둘 다 통과
- 1→10: 1.3505 > 1.3009
- 10→30: 0.340621 > 0.340600 (여유 2e-5)

## 소유권
- 10M·30M: TRUE < SHUFFLE·TOKEN 통과
- **1M: TOKEN 5.3057 < TRUE 5.3320** → 실패

다음: hyp99 complementary (emb_scale=1-bit_scale)로 1M을 hyp95형 순수 비트로.
