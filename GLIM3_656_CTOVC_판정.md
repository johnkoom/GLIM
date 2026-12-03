# GLIM3-656 Conditional Triadic Open-Vocabulary Composer 판정

## 결론

**FAIL — 독립/조건부 C/J/T 출력조립 축을 닫는다.**

- combined TRUE `7.57236 BPC`, TOKEN `8.36239`, SHUFFLE `7.36242`.
- generic TRUE `5.85562`; TOKEN/SHUFFLE 대비 **`+3.38685/+2.14315`**.
- ㅋ TRUE `9.28909`; TOKEN/SHUFFLE 대비 **`-1.80679/-2.56302`**.
- combined는 TOKEN 대비 `+0.79003`이지만 SHUFFLE 대비 `-0.20994`로 실패했다.
- step0 joint grid 오차 0, 누출 0, 세 팔 240,388 params, finite, known dense 보존.

독립 product의 조건의존 결함을 정확한 chain rule로 고쳐도 희귀 초성 ㅋ를 첫 조건
확률에서 잃었다. 예측 순서·family별 순서를 결과를 본 뒤 탐색하지 않는다. 652–656은
generic 구조 소유권 증거만 남기고 unseen-output 알고리즘에서는 봉인한다.

코드 SHA256: `86f44c3cc431b7f7b4cc9004c12eeb3f62482fb00041216d741cb95686ffd4b4`.
