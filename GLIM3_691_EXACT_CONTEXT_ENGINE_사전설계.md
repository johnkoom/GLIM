# GLIM3-691 exact context engine 사전설계

691은 GLIM 후보가 아니라 689 관계문법을 실을 **절대성능 엔진 자격시험**이다.
10M train의 exact character context를 order 0..4로 세고, 낮은 order 분포를
Dirichlet prior로 쓰는 lossless joint-token PPM을 2M heldout에 평가한다.

```text
p_d(y|c) = (n(c,y) + beta * p_(d-1)(y)) / (n(c) + beta)
```

heldout BPC `<=2.75`일 때만 다음 판에서 최저 backoff를 689 TRUE/SHUFFLE 관계문법으로
교체해 GLIM 소유권을 묻는다. 2.75를 못 넘으면 exact memory와 GLIM backoff 결합도
트랜스포머 대체 후보로 열지 않는다.
