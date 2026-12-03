# GLIM4-01 consensus-gated resonance 10M 사전설계

- 2,048-bit resonance는 local보다 `0.037870 BPC` 좋아졌지만 약한 top match까지 항상 투표시켜 봉인선 `0.05`에 못 미쳤다.
- 새 규칙은 32-bit key 중 최소 24개(75%)가 XNOR 일치할 때만 top-4 successor vote를 켠다. forward는 정수 popcount 문턱이며, backward만 sigmoid STE를 쓴다.
- memory 2,048, same-phase, top-4, channel128, 5,000 steps, 파라미터 수와 기존 `0.10/0.05` 통과문은 그대로다.
- fresh calibration `val[825,000:837,500]`, test `val[837,500:887,500]`; cache-off local도 새로 학습한다.
- 실패하면 similarity 문턱 숫자 조절은 반복하지 않는다.

