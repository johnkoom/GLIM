# GLIM4-01 Counterfactual Persistent Structural Track 10M 사전설계

지속 offset track은 TRUE에서 local 대비 `0.107009 BPC`를 만들었지만 TOKEN도
`0.099865 BPC`를 얻었다. 따라서 대부분은 canonical 구조주소가 아니라 generic 반복복사다.

새 구조는 같은 2,048-bit ring과 32-bit track을 유지하되 후보를 다음처럼 제한한다.

1. 현재와 과거의 최근 32개 **semantic GLIM phase 궤적이 전부 동일**해야 한다.
2. 같은 32개 raw bit가 전부 동일한 후보는 제외한다.
3. 즉, 문법적 위치 배열은 같지만 실제 초·중·종 payload가 다른 부분구조 공명만 hard top-4로 읽는다.

선택된 offset은 32결정 동안 같이 전진하고 값은 과거 포인터의 다음 raw bit다. 연산은
phase equality, XOR/XNOR, popcount, 고정 offset 이동, hard top-k뿐이다. learned key는 binary며
token ID, embedding, dense token vector, Transformer, 외부 모델은 없다.

- 64-bit local floor, channel128, key32, ring2048, track32, top4, 5M+5M, 5,000 steps 고정.
- fresh calibration `val[950,000:962,500]`, test `val[962,500:1,000,000]`.
- 통과문: base 대비 `>=0.10 BPC`, matched local 대비 `>=0.05 BPC`, partial candidate coverage 양수,
  residual weight/cache gain 양수, finite.
- 실패하면 exact-copy 제거형 persistent structural resonance 계열은 닫고 40M으로 보내지 않는다.

