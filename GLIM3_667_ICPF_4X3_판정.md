# GLIM3-667 ICPF 4x 3-seed 판정

- 판정: `4X_3SEED_PASS`.
- seed 667101: TRUE `4.11675`; TOKEN/SHUFFLE 우위 `+0.10123/+0.10623`, CI 하한 `+0.06493/+0.06859`.
- seed 667102: TRUE `4.06970`; TOKEN/SHUFFLE 우위 `+0.14638/+0.09781`, CI 하한 `+0.10339/+0.05845`.
- seed 667103: TRUE `4.14972`; TOKEN/SHUFFLE 우위 `+0.07569/+0.07172`, CI 하한 `+0.04054/+0.04150`.
- 3-seed 평균: TRUE `4.11206`, body gain `+2.75716`, TOKEN/SHUFFLE 우위 `+0.10776/+0.09192 BPC`.
- 세 seed 모두 사전 게이트 5/5 통과; min-count 2, beta 1, memory mix 0.60 재현.

승격 범위: GLIM 비트의 새 글자 cold-start prior와 exact-ID causal memory의 결합 알고리즘.
미승격 범위: 전체 토큰 full-LM BPC, GLIM120 교체, Transformer 우위.
