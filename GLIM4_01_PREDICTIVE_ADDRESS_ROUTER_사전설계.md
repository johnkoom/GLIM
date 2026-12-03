# GLIM4-01 Predictive Address Router 사전설계

고정 7주소를 똑같이 섞은 장부는 bigram을 `0.138893 BPC` 개선했지만 TOKEN 대비
`0.027954`에 그쳐 폐기됐다. 다음 판은 주소 종류별 다음-글림 확률을 따로 유지하고,
calibration likelihood만으로 전역 혼합비를 학습한다. 글자를 벡터로 바꾸지 않으며
학습값은 7개 주소의 신뢰도와 bigram 신뢰도뿐이다.

- 최근 64글자, 7개 초·중·종 부분주소, 완전 두 글자 일치 제외 계약은 유지한다.
- 각 주소가 가리킨 causal successor GLIM code/length의 정규화 분포를 별도 계산한다.
- EM mixture는 calibration에서만 학습하고 test에 고정한다.
- TRUE/SHUFFLE/TOKEN 각각 동일한 학습 자유도를 준다.
- test gate: bigram 대비 `>=0.10 BPC`, TRUE가 SHUFFLE/TOKEN보다 각각 `>=0.05 BPC`,
  모든 CI95 양수.
- 실패하면 이 7주소 계열 전체를 닫고 주소 원리를 교체한다.
