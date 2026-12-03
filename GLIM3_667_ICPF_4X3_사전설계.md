# GLIM3-667 ICPF 4x 3-seed 사전설계

- 1x와 동일 code, cache, 10M 고정 문자 split 및 40% GLIM prior floor.
- `train_chars=40,000,000`, `steps=1,200`, batch 16, seq 64.
- seeds `667101`, `667102`, `667103`.
- 각 seed final에서 body gain `>=0.50` CI 양수, TOKEN/SHUFFLE 우위 `>=0.03` CI 양수.
- 3/3 통과 전에는 full-LM·범용 승격 금지.
