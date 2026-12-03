# GLIM4-01 XNOR Resonant Successor Memory 사전설계

## 알고리즘

각 사건 `(..., a, b -> y)`를 다음 raw-bit key/value로 저장한다.

- key: `[GLIM64(b), GLIM64(a) XOR GLIM64(b)]` 128 bit.
- value: successor `GLIM64(y)`.
- query: 같은 128-bit field를 XNOR-popcount하여 train 사건 top-64를 검색.
- read: top-64의 successor frame 투표. 학습 projection·embedding·token head 없음.

exact character bigram을 바닥 확률로 두고 calibration에서 memory mixture alpha만
`[0,.125,.25,.5,.75,1]` 중 선택한다. TOKEN arm도 동일 frame multiset/검색/투표다.

## 대격차 gate

- 100K train, 25K calibration, untouched 25K test.
- exact bigram 대비 TRUE `>=0.25 BPC`, paired CI95 low 양수.
- TOKEN-TRUE `>=0.15 BPC`, paired CI95 low 양수.
- TRUE alpha 양수, finite, frame multiset 동일.

실패하면 raw-XNOR successor attention을 폐기한다. 통과 전 모델 제작·K/temperature 조정 금지.
