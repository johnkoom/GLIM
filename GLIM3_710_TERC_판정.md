# GLIM3-710 TERC 판정

## 결론

`KILL_TERC_PRODUCT_OWNERSHIP_FAIL`

| 팔 | untouched 2M BPC |
|---|---:|
| EXACT_TOP_CONTEXT | **4.710766** |
| FLAT768 | **4.713480** |
| TERC | 4.735691 |
| MHTEA | 4.742708 |
| TOKEN | 4.869798 |
| SHUFFLE | 4.877204 |
| EXACT_BIGRAM | 4.931124 |

- TERC는 bigram을 `+0.19543 BPC` 이겼다.
- TOKEN/SHUFFLE 대비 학습주소 신호는 `+0.13411/+0.14151 BPC`였다.
- 그러나 FLAT768보다 `-0.02221 BPC`; product 소유권은 실패했다.
- full tuple unique rate `0.439`; 세 단계가 여전히 중복상태를 만들었다.
- FLAT768은 8,192-row exact 상한과 불과 `0.00271 BPC` 차이다.

## 닫는 범위

정적 기호 product, 독립 미래지평 product, 순차 residual product를 모두 닫는다. 같은
사건을 여러 categorical 축의 Cartesian product로 표현하는 방식은 predictive flat
state보다 좋지 않았다. 축·단계·상태수·온도 튜닝은 하지 않는다.

다음 허용 구조는 각 비트가 독립 축이 아니라 **이전 비트가 연 부분주소 안에서만 의미를
갖는 조건부 이진 경로**다. prefix마다 실제 확률 교정 장부가 있어야 하며, 같은 row
예산의 flat state를 이겨야 한다.

## 근거

- `GLIM3_710_TEMPORAL_ERROR_RESIDUAL_CRYSTAL_AUDIT.py`
- `GLIM3_710_TERC_SMOKE.json`
- `GLIM3_710_TERC_AUDIT.json`
