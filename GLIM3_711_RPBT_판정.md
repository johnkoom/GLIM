# GLIM3-711 RPBT 판정

## 결론

`KILL_RPBT_CPU_GATE_FAIL`

| 팔 | untouched 2M BPC |
|---|---:|
| EXACT_TOP_CONTEXT | **4.710766** |
| FLAT768 | 4.712703 |
| FLAT256 | **4.724193** |
| RPBT254 | 4.741173 |
| TOKEN | 4.902995 |
| SHUFFLE | 4.903288 |
| EXACT_BIGRAM | 4.931124 |

- RPBT는 TOKEN/SHUFFLE보다 `+0.16182/+0.16212 BPC` 좋았다.
- 254 rows로 FLAT768에 `0.02847`, exact 8,192 rows에 `0.03041 BPC`까지 접근했다.
- 그러나 같은 row 예산 FLAT256보다 `-0.01698 BPC`였고 평균 경로가 `15.85`,
  최대 `26`이라 등록 계산문도 실패했다.

## 닫는 범위

offline predictive residual을 2-means로 재귀 분할하고 prefix마다 확률을 교정하는 방식은
flat predictive clustering보다 품질·경로비용 모두 낫지 않았다. leaf 수·균형규칙·깊이·
smoothing 조정은 하지 않는다.

문헌상 prediction suffix tree, CTW, PPM은 이미 확립된 범용 계열이다. 따라서 그 구조를
GLIM 이름으로 재포장하지 않는다. 다음 후보는 tree를 만드는 것이 아니라, 가역 GLIM
frame의 실제 비트열이 같은 codeword multiset의 재배열보다 압축 가능한 시간언어인지
직접 묻는다.

## 근거

- `GLIM3_711_RECURSIVE_PREDICTIVE_BIT_TRIE_AUDIT.py`
- `GLIM3_711_RPBT_SMOKE.json`
- `GLIM3_711_RPBT_AUDIT.json`
