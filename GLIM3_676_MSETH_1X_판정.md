# GLIM3-676 Mass-Split Exact/Triadic Hybrid 1x 판정

- 판정: `MASS_SPLIT_TRIADIC_1X_PASS`; 4x·3시드 허용.
- full heldout BPC: BASE `6.11045`, TRUE `5.92135`, TOKEN `6.00369`, SHUFFLE `5.97408`.
- TRUE utility `+0.18910`, TOKEN/SHUFFLE 소유권 `+0.08234/+0.05273 BPC`.
- CI95 하한 `+0.16574/+0.06866/+0.03878`; 사전 게이트 3/3 통과.
- 전 팔 336,896 params, hybrid useful 336,813, padding 83, step0 max arm error `4.77e-7`.
- head 253 tokens는 train 빈도만으로 90.04464% 질량; validation/target loss 미사용.
- tail TRUE/SHUFFLE tuple multiset 동일, moved 100%, TOKEN 1,558 unique triples, finite.

코드 SHA256: `ad76fcfa9acd58e71dd0cda821d85425112639bee77ebb867be05a5f2d5814c1`.
