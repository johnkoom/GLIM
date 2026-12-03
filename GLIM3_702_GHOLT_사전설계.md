# GLIM3 702 — GHOLT 사전설계

`GHOLT = GLIM Hierarchical Orthogonal Logit Transport`.

기존 factor output은 GLIM 소유권은 컸지만 dense joint softmax의 표현력을 잃어 품질세금을
냈다. GHOLT는 어휘축의 dense 자유도 `V x H`를 하나도 줄이지 않고, GLIM 초·중·종
부분주소가 만드는 부분공간에서만 정확한 직교 반사를 수행한다.

```text
F[token] = [onehot(cho), onehot(jung), onehot(jong), nonhangul]
U = orthonormal_basis(column_space(F))
Q = I - 2 U U^T
E_effective = E0 + Q Theta
```

`Q^T Q = I`, `Q^-1 = Q`라서 `Theta`와 dense embedding/output weight는 일대일이며
표현력·파라미터 수가 완전히 같다. `E0`는 모든 팔이 공유하는 scratch random 고정
초기값이고 `Theta=0`에서 시작하므로 step0 effective weight와 logits도 exact 동일하다.

입력 lookup과 joint output은 같은 `E_effective`를 쓰며, 매 forward에서 GLIM
부분주소 투영 `U(U^T Theta)`가 실제 계산된다. target 오차는 `Q`를 거쳐 초·중·종을
공유하는 행으로 운반되지만 exact lexical residual 자유도도 그대로 남는다.

## 대조군

- GI: 같은 rank의 coordinate subspace. 반사는 행 부호만 바꾸며 토큰 간 운반은 0.
- TRUE: canonical GLIM 부분주소 subspace.
- TOKEN: TRUE subspace의 전체 Hangul 행 완전이동.
- SHUFFLE: 학습빈도 8등분 안에서 행 완전이동.
- TF: 같은 tied token weight/parameter/학습토큰 Transformer.

모든 role 팔은 같은 rank, eigenvalue multiset, matmul 수, parameter 수를 쓴다. 702는
수학·오차운반 감사만 수행한다. TRUE transport energy가 실제 canonical partial neighbor에
TOKEN/SHUFFLE보다 `+0.15` 이상 집중되고 직교·역변환·step0가 통과할 때만 703 몸통을 연다.

