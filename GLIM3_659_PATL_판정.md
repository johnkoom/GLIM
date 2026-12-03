# GLIM3-659 Partial-Address Trust Ledger 판정

## 결론

**FAIL — 부분주소로 alpha 신뢰도만 전이하는 방식은 부족하다.**

- 648 seed648101 계약 SHA 전부 일치, step0·endpoint 오차 0, 누출 0, finite.
- generic TRUE gain `-0.04229 BPC`, ㅋ TRUE gain `+0.01335`; 둘 다 승격 실패.
- generic TRUE 소유권도 TOKEN/SHUFFLE 대비 `-0.04229/-0.00099`.
- ㅋ에서는 SHUFFLE 대비 `+0.07591`, CI95 `[+0.05678,+0.09469]`로 부분주소
  의미 신호가 남았지만 TOKEN 대비와 절대 이득은 실패했다.
- TRUE/SHUFFLE partial-key 공유량은 유사하고 TOKEN은 공유 0이라 대조 계약은 작동했다.

초·중·종 키가 의미를 일부 보존해도, 과거 alpha 손실 평균은 문맥별 다음 글자 예측을
충분히 전달하지 못한다. alpha trust ledger는 닫고, 다음은 부분키가 과거의 실제 후속
분포를 직접 조회해 joint output probability에만 섞는 장부를 시험한다.

코드 SHA256: `d9d4aa022a427997e9c3cf4b4723317c33eaeb4c8ab6dd4fc9d7b8c94c133af4`.

