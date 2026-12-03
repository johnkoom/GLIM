# GLIM3-658 Counterfactual OOV Conflict Router 판정

## 결론

**FAIL — 현재 실행의 불확실성만으로 OOV 조립 신뢰도를 고를 수 없다.**

- 648 seed648101 계약 SHA 전부 일치, step0·endpoint 오차 0, 누출 0, finite.
- 선형 router train AUC는 TRUE/TOKEN/SHUFFLE `0.675/0.764/0.758`.
- 새 generic 문자 TRUE test AUC `0.426`, routed gain `-0.00062 BPC`.
- 새 ㅋ 문자 TRUE test AUC `0.580`, routed gain `+0.00639 BPC`; CI95는 0을 포함.
- 모든 성능·소유권 게이트 실패.

층별 embedding/hidden/logit 전달 특징은 calibration 문자를 외웠지만 새 문자로
일반화하지 않았다. 657 target-open headroom을 현재 분포의 confidence router로
회수하는 축은 닫는다. 다음은 예측 순간의 자신감이 아니라 과거에 관측된 후속 손실을
GLIM 초·중·종 부분주소별로 축적하여 새 문자에 전이하는 장부를 시험한다.

코드 SHA256: `7912c18d72ba7ff144454876399ab4082759cec4ed846c965853d7e3c91adf45`.

