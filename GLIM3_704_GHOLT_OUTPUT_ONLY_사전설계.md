# GLIM3 704 — GHOLT Output-Only 사전설계

703은 TRUE가 TOKEN/SHUFFLE보다 `+0.0480/+0.0156 BPC` 좋았지만 GI에는
`-0.0494 BPC`였다. tied weight 때문에 next-target 구조용 오차운반이 context input
embedding update에도 강제로 적용된 것이 원인 경계다.

704는 입력을 모든 팔이 같은 scratch dense embedding으로 분리하고, GHOLT를 joint
output weight에만 둔다. 출력은 여전히 완전한 `V x H` 자유도와 joint softmax를 가진다.

직교 투영은 dense `U(U^T theta)`로 계산하지 않고 GLIM 부분주소 scatter/gather로
정확히 계산한다.

```text
s = F^T theta                       # 초·중·종 주소별 gradient/state 합
c = pinv(F^T F) s
P theta = F c
Q theta = theta - 2 P theta
W_out = W0 + Q theta
```

`F` 한 행의 nonzero는 한글이면 초·중·종 3개뿐이다. TRUE/TOKEN/SHUFFLE는 같은
행 multiset과 rank 67, GI는 같은 rank의 coordinate subspace를 쓰므로 파라미터와
transform tensor shape는 같다. `theta=0`에서 전 팔 output weight/logits가 exact 같다.

등록 문턱은 703과 동일하다. 실패하면 reflection 세기·rank·LR·희귀빈도 gate를
조정하지 않고 exact orthogonal transport 계열을 닫는다.

