# GLIM3-713 GVES 판정

## 결론

`KILL_GVES_1M_GATE_FAIL`

| 팔 | 1M/200K BPC |
|---|---:|
| TOKEN_BIGRAM | **4.872297** |
| TRUE GVES | 5.248023 |
| SHUFFLE | 5.393623 |
| TOKEN | 5.412206 |

- TRUE는 TOKEN보다 `+0.16418 BPC` 좋아 등록선을 통과했다.
- TRUE는 SHUFFLE보다 `+0.14560 BPC` 좋아졌지만 등록선 `+0.15`에 `0.00440` 미달했다.
- TRUE 절대 BPC `5.24802`는 `<=5.25`를 통과했다.
- 그러나 token bigram보다 `0.37573 BPC` 나빠 핵심 절대성능 문턱은 실패했다.
- 평균 실행길이 TRUE `20.52`, SHUFFLE `21.96`, TOKEN `24.75 bits/char`; exact decode,
  pair multiset, hash drop 0, finite는 통과했다.

## 판정 경계

GVES 단독은 승격하지 않는다. payload/length/context/smoothing 조정은 금지한다.

관측 bit predictor는 prefix-free 합법 GLIM codeword 밖의 bitstring에도 확률을 배분한다.
다음 한 판은 11,172 한글+special 합법어 전체를 정확 합산해 character probability를
재정규화하는 별도 grammar projection이다. 이는 713의 노브 조정이 아니라 출력확률의
정의역을 GLIM 언어로 제한하는 연산이다. 그 판도 bigram을 못 이기면 raw-bit 기반
grammar 계열을 닫는다.

## 근거

- `GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT.py`
- `GLIM3_713_GVES_SMOKE.json`
- `GLIM3_713_GVES_1M_AUDIT.json`
