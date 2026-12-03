# GLIM 152 - SSSI-HRM

151의 실패 원인은 같은 글자·bigram이 다시 나와도 다음 값이 하나가 아니라는
것이었다. 152는 최종 XL 문맥상태와 GLIM 부분주소를 곱한 **상황주소**를 쓴다.

```text
u_t = norm(P h_t)

K(t,s) = <u_t,u_s> * S(x_t,x_s)

S(x,y) = (1 + wc[cho_x=cho_y] + wv[jung_x=jung_y]
            + wj[jong_x=jong_y] + wf[x=y])
           / (1 + wc + wv + wj + wf)
```

이 커널은 문맥 커널과 GLIM 구조 커널의 텐서곱과 같다. `K`를 GLIM150의
Fenwick 관계행렬 `C_l`과 자기색인 `A_l`에 넣는다.

```text
A body only
B context-only GSI-HRM
D context x true GLIM component kernel
E context x frequency-matched shuffled component kernel
```

본체는 동결하고 기억기만 1,000스텝 학습한다. D가 A를 `0.050`, B와 E를
각각 `0.020 BPC` 이겨야 joint 50M으로 간다.
