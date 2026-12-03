# GLIM3-652 C/J/T Open-Vocabulary Composer 판정

## 결론

**combined FAIL / generic OOV 강신호 PARK.**

- generic unseen target: TRUE `6.28091 BPC`, TOKEN `8.08758`, SHUFFLE `7.80038`.
  소유권 **`+1.80667/+1.51947`**.
- ㅋ unseen target: TRUE `10.31761`, TOKEN `8.24459`, SHUFFLE `7.65477`.
  소유권 `-2.07302/-2.66284`.
- combined TRUE `8.29926`, TOKEN `8.16609`, SHUFFLE `7.72757`: 최종 FAIL.
- known dense BPC는 `6.02653/6.02889/6.02444`로 보존, step0 output 오차 0.

C/J/T marginal product는 일반 heldout 조립에는 매우 강하지만, 초성 ㅋ family의
조건의존을 심하게 틀린다. 반대로 649의 58-bit codebook은 ㅋ에 강했다. 두 전문가를
전역 혼합하지 않고 **후보 row family별로 라우팅**하는 한 판만 허용한다.

코드 SHA256: `79987b35a054698db766162c4198851fa5aa64b31d3580e787598a9a1a898e1b`.
