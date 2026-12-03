# GLIM3-671 Relational Jamo Transition Ledger 사전설계

667이 증명한 것은 현재 글자 조각이 다음 글자 예측에 주는 관계 신호다. 671은 hidden
잔차나 완성글자 softmax 대신 알려진 한글 전이에서 다음을 직접 센다.

- `P(C_next | T_prev)`
- `P(J_next | C_next, J_prev)`
- `P(T_next | C_next, J_next, T_prev)`

known Hangul target만 장부에 넣고 미관측 후보의 초·중·종 조합 확률을 계산한다.
TRUE / exact token-ID address / 빈도대 tuple-shuffle는 같은 장부 크기·스무딩·연산이다.

- old/666/667/669/670을 제외한 새 문자. 초성별 최소 1개씩 포함한 cal/dev/final 54/54/54.
- cal은 beta/temperature, dev는 uniform 혼합 alpha, final은 뒤에 한 번만 평가.
- gate: uniform `+0.50`, TOKEN/SHUFFLE 각각 `+0.10 BPC`, CI 양수, clean-stream `+0.001`.
- 통과 전 4배·3시드 금지.

## 스모크 후 봉인값

- code SHA256: `8d941c3707283bb565c73720cb0c23aed0b3f745fcb021c597322434bf9b8117`
- cal/dev/final SHA256: `6b913592b88718bf368860b152c2a00116adc2fe5f83d52cbeeacfdf5cee6ee9` / `cc4382fb94d4ba44c008db9021695dd0a6a93369bfb1b80f205c347d6aa614e9` / `eba2c1a6eb11d814fa1b35289b71b7313271bb33bace02b38342470e8f6333c8`
- fresh final 54자, validation 1,152회; 이전 모든 시험과 overlap 0
- 동일 table shapes C `[29,19]`, J `[22,19,21]`, T `[29,19,21,28]`
- smoke: TRUE alpha 0.5, TOKEN 0, SHUFFLE 0.1; `RELATIONAL_JAMO_LEDGER_SMOKE_PASS`, final 미평가
