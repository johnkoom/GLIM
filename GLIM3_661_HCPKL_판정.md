# GLIM3-661 Hierarchical Contextual Partial-Key Ledger 판정

## 결론

**FAIL — 긴 문맥키 공유율 우위가 후속 예측 소유권으로 이어지지 않았다.**

- 648 seed648101 계약 SHA 전부 일치, test 전 장부 동결, 누출 0, finite.
- TRUE gain generic `+0.00522`, ㅋ `+0.03403 BPC`; CI95 양수지만 크기 미달.
- generic TRUE 소유권 TOKEN/SHUFFLE `+0.00328/+0.00243`.
- ㅋ TRUE 소유권 TOKEN/SHUFFLE `+0.00988/-0.00238`; SHUFFLE이 더 좋았다.
- ㅋ TRUE는 order2/3 조회 2,719건, SHUFFLE은 221건이었지만 predictive value는 없었다.

긴 구조키가 더 많이 겹친다는 사실만으로 calibration 후속분포가 test에 전이되지는 않는다.
고정 calibration context ledger를 닫는다. 다음은 test 시계열에서 예측 후 관측된 target만
장부에 추가하는 causal online memory를 마지막으로 검증한다.

코드 SHA256: `0569b572b602455b46a53d422687121b1ff015c4840a306792d857d08a8d7fa9`.

