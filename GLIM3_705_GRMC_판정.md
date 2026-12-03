# GLIM3-705 GRMC 판정

판정: `KILL_GRMC_PREFLIGHT_GATE_FAIL`

train 10M에서만 팔별 1,024개 macro를 고정하고 untouched 2M을 평가했다. 모든 팔의
원문 exact decode와 macro budget 감사는 통과했다.

| arm | order-2 proxy BPC/원문글자 | encoded event rate |
|---|---:|---:|
| TOKEN | **4.096946** | **0.821238** |
| TRUE | 4.484532 | 0.947495 |
| SHUFFLE | 4.477842 | 0.947521 |

TRUE는 TOKEN보다 `0.387586 BPC` 나쁘고 SHUFFLE보다도 `0.006690 BPC` 나쁘다.
TRUE 사건율은 최선 control의 `1.15374x`라 요구한 10% 절감과 반대다.

따라서 canonical 초·중·종 delta 열이 표면 글자열보다 재사용 가능한 시간 macro를
만든다는 가설은 기각한다. macro 수·최대길이·PPM 차수·word boundary를 조정하지 않고
relational macrocode 계열을 닫으며 GPU 모델을 구현하지 않는다.

근거: `GLIM3_705_GLIM_RELATIONAL_MACROCODE_AUDIT.py`,
`GLIM3_705_GRMC_AUDIT.json`; code SHA256
`dfdf8df37d4a7ca26671c7fd8122f37efe295df3e8499a91dfca5aa6b490bd53`.
