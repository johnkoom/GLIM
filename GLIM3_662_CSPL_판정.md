# GLIM3-662 Causal Streaming Partial-Key Ledger 판정

## 결론

**FAIL AS GLIM — causal online memory는 매우 강하지만 exact TOKEN memory가 더 강하다.**

- 예측 후 target 관측·갱신 순서, 시간순 test 처리, 648 계약 SHA, 누출 0, finite 통과.
- TRUE gain generic `+1.91919`, ㅋ `+1.93548 BPC`; 절대 성능은 매우 크다.
- TOKEN gain은 `+2.23918/+2.65587`, SHUFFLE은 `+1.95719/+2.43037`.
- TRUE 소유권은 generic TOKEN/SHUFFLE `-0.32000/-0.03800`,
  ㅋ `-0.72039/-0.49489`; 명확한 실패.

온라인 후속기억 자체는 강력하지만 관측이 누적된 뒤에는 조각주소보다 exact identity가
더 정확하다. 659–662 GLIM 부분키 장부 축을 봉인한다. 다음은 첫 관측 전에는 648 GLIM
조합을 쓰고, 충분히 관측된 뒤에는 팔 공통 exact-ID online memory로 인계한다.

코드 SHA256: `c7b9c2687ef4a22e47952213501ad25c0c63eb99f9ff06ee2008c023b73f813e`.

