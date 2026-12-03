# GLIM3 693 TRSL 사전설계

## 이름

**Triadic Routed State Lattice**

683은 강한 query-conditioned temporal body를 만들었지만 GLIM은 key에 작은 additive
bias로만 들어가 `TF-TRUE +0.19901`, `SHUFFLE-TRUE +0.02497`에서 소유권 문턱을
놓쳤다. 693은 gate/basis를 튜닝하지 않고 기억의 topology를 바꾼다.

각 층은 G 하나와 초19·중21·종28의 상태 bank를 가진다. 현재 글자의 실제 GLIM
부분주소가 세 bank의 write 위치를 정하고, 문맥 query가 모든 bank와 로그 시간기저를
읽는다. 초·중·종 read와 세 쌍의 곱을 joint body로 결합한다.

```text
S_r[k,m,t] = lambda_m S_r[k,m,t-1]
             + (1-lambda_m) 1[phi_r(x_t)=k] v_r(h_t)

o_r(t) = sum_k sum_m softmax(q_r(h_t))_k
                         softmax(b_r(h_t))_m S_r[k,m,t]

h'_t = h_t + W[o_G,o_C,o_J,o_T,o_C*o_J,o_J*o_T,o_T*o_C]
```

TRUE/TOKEN/빈도대 SHUFFLE는 같은 triple multiset, 파라미터, 초기값, batch schedule을
쓴다. role read gate는 0에서 시작해 step0 logits를 같게 만든다. 출력은 dense joint
character softmax다. 외부 pretrained model·weight·embedding·teacher는 없다.

승격선은 `TF-TRUE >= 0.15 BPC`, `SHUFFLE-TRUE >= 0.05 BPC`다. 실패하면 bank 수,
반감기, gate를 튜닝하지 않는다.

