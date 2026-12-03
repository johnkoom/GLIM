# GLIM3-690 WGPR 사전설계

`WGPR = Word-level GLIM Program Reuse`.

한글 단어 `x0...xn`을 `시작음절 x0 + 초중종 모듈러 차분 프로그램 r1...rn`으로
정확히 표현한다. 학습에서 본 프로그램은 다른 시작음절에 적용해 새 단어를 조립할
수 있다. 이는 완성단어 사전이나 문자 n-gram과 달리 표면이 다른 단어 사이의 관계
프로그램을 공유한다.

사전감사는 10M train 단어에 프로그램 장부를 만들고 2M heldout의 **학습에 없던
완성단어**만 본다. 같은 프로그램이 다른 시작음절에서 이미 관측됐는지 TRUE와
빈도대 완전 SHUFFLE로 비교한다.

```text
TRUE cross-start reusable unseen-word character rate >= 0.15
TRUE - SHUFFLE rate >= 0.05
```

둘 다 통과할 때만 프로그램 선택 확률모델을 만든다. 이 감사는 범위만 재며 성능을
주장하지 않는다.
