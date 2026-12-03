# GLIM3-672 Two-Step Relational Backoff 사전설계

671의 GLIM 소유권은 유지하되 영향력을 키우기 위해 직전 두 글자의 component history를 쓴다.

- `P(C_next | T_prev, T_prev2)`
- `P(J_next | C_next, J_prev, J_prev2)`
- `P(T_next | C_next, J_next, T_prev, T_prev2)`

2-step 확률은 671의 1-step 확률을 Dirichlet prior로 사용해 sparse row에서 자동 backoff한다.
TRUE/TOKEN/빈도대 SHUFFLE는 동일 table shape·beta·연산을 유지한다.

- 671까지 모든 문자를 제외한 새 global-frequency cal/dev/final 54/54/54.
- cal은 2-step prior strength/temperature, dev는 uniform alpha, fresh final 최초 1회.
- 671과 같은 `+0.50/+0.10/+0.10`, clean-stream `+0.001` gate.

## 봉인 고정

- code SHA256: `af72aad65516092f4b5bed34735086b39f995791bd2e67792a746e3847361c92`
- fresh holdout SHA256: `37729603a48064b165409b21aee9ff5c29ec41fd1fb55937f758cc3b69949c07`
- smoke: `TWO_STEP_RELATIONAL_SMOKE_PASS`
- smoke final: `UNTOUCHED`, previous overlap `0`, finite `true`
