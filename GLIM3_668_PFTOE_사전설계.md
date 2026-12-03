# GLIM3-668 Probability-Floor Triadic Output Expert 사전설계

667의 `GLIM prior floor + exact expert cap`을 전체 토큰 출력 확률로 옮긴다. 동결
GLIM120 joint softmax를 40% 보존하고, 초·중·종 조건부 장이 만든 `body+residual`
분포를 최대 60%만 섞는다. step0 residual 0에서는 body와 정확히 같은 확률이다.

- TRUE / exact token-ID 삼항주소 / 빈도대 tuple-shuffle 세 팔은 동일 초기값·파라미터 수.
- 동결 GLIM120, train/cal/test 창 분리, 고정 mix로 test-target routing 없음.
- 635의 unconstrained logit residual과 636의 full-strength exact memory를 반복하지 않는다.
- 1x gate: body `+0.010`, TOKEN·SHUFFLE 각각 `+0.005 BPC`, 모든 paired CI 양수.
- 통과 전 3시드·확대·2G 재학습 금지.

Claim boundary: frozen-body full-token 출력 스카우트이며 end-to-end 승격은 아니다.

## 스모크 후 봉인값

- code SHA256: `20dbed67cfea07de0718e178688ba291bac89df49f641d5a73df2dc524bb838d`
- GLIM120 checkpoint SHA256: `c29d7a8787410198378b2b6dd66588caa3b985db8588fd07042e7aa296dfd15d`
- checkpoint: step `156367`, T512, 12층, 46,156,282 params, vocab 2362, strict checks all true
- 각 arm 27,889 params; frozen body trainable params 0
- step0 residual 0, body probability identity max error `2.3842e-7`
- cal/test overlap 0, remap 없음, probability-sum error `3.5763e-7`, finite
- smoke: `PF_TRIADIC_OUTPUT_SMOKE_PASS`; 별도 effective seed 사용
