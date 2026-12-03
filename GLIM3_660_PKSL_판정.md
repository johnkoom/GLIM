# GLIM3-660 Partial-Key Successor Logit Ledger 판정

## 결론

**FAIL — 후속분포 장부는 절대 개선하지만 GLIM 소유권이 없다.**

- 648 seed648101 계약 SHA 전부 일치, test 전 장부 동결, 누출 0, finite.
- TRUE gain generic `+0.01037`, ㅋ `+0.03194 BPC`; CI95는 모두 양수지만 크기 미달.
- generic TRUE 소유권은 TOKEN/SHUFFLE 대비 `+0.00843/+0.00729`.
- ㅋ는 TOKEN 대비 `+0.00779`, SHUFFLE 대비 `-0.00616`; 랜덤 부분키 장부가 더 좋았다.
- 세 팔 모두 tune에서 mix `0.02`를 골라 후속 unigram/부분키 장부의 범용 보정이 확인됐다.

부분키만으로 후속을 저장하면 문맥을 잃어 랜덤 그룹도 같은 이득을 얻는다. 고정 무문맥
successor ledger는 닫는다. 다음은 `(문맥 suffix, 초/중/종 부분키)`의 가장 긴 관측 키를
선택하고 없으면 짧은 키로 후퇴하는 계층형 장부를 시험한다.

코드 SHA256: `e887672c5291bbc3acff120b97c8df5b263e1853e85b0fcc2fb9792c9c1b8c00`.

