# GLIM4-01 Predictive-Field Bilinear Resonance 사전설계

diagonal successor-correlation bit metric은 alpha 0이었다. 다음 metric은 모든 context bit와
모든 successor GLIM bit의 교차 연산자를 한 번에 푼다.

`W = (X^T X + I)^-1 X^T Y`

- X: centered `[current GLIM64, previous XOR current GLIM64]` 128 bits.
- Y: centered successor GLIM64 64 bits.
- event representation: normalized `Z = XW`.
- structural similarity: `cosine(Z_query, Z_memory)` = bilinear `q^T W W^T k`.
- 같은 current frame은 전부 제외하고 top-64 successor를 읽는다.
- exact bigram+raw exact-pair memory 5.701 BPC floor는 고정한다.

ridge 1/N scaling, cosine, top64, temperature 0.05를 고정하고 alpha만 calibration grid에서
선택한다. gate: floor 대비 +0.15, TOKEN 대비 +0.15, paired CI 양수. 실패하면 선형/이차
GLIM predictive metric 계열을 닫는다.
