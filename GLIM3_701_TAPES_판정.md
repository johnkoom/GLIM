# GLIM3 701 TAPES 판정

`KILL_TAPES_SCREEN_GATE_FAIL`

| arm | heldout BPC |
|---|---:|
| TF | 5.48040295 |
| GI | 4.88735294 |
| TRUE | 4.88402748 |
| TOKEN | **4.87867498** |
| SHUFFLE | 4.88220739 |

- `TF-TRUE +0.59637547`: generic tensor recurrence의 큰 품질 신호.
- `GI-TRUE +0.00332546`: GLIM 프로그램 몫은 사실상 0.
- `TOKEN-TRUE -0.00535250`, paired CI95 `[-0.008306, -0.002400]`:
  임의 주소가 canonical보다 유의하게 우수.
- `SHUFFLE-TRUE -0.00182009`: canonical 소유권 없음.
- TRUE/TF wall time `1.242108x`: 등록 속도문은 통과.
- params TF `23,020,032`, TAPES `23,022,557`, 차이 `+0.01097%`.

실제 `X/Y/O/UP/DOWN/LEFT/RIGHT` 작용자를 학습 가능하게 만들고 초·중·종 독립
tensor mode에서 실행해도 692의 결론이 뒤집히지 않았다. 따라서 원시명령의
절대주소를 recurrent state transition으로 쓰는 계열은 닫는다. 다음 후보에서
operator/mode/gate/decay를 바꾸는 재시험은 금지한다.

근거: `GLIM3_701_TAPES_SCREEN_MERGED.json`,
`GLIM3_701_PRIMITIVE_COMPILER_FUSED_CUDA_AUDIT.json`,
`GLIM3_701_TAPES_DUAL_FUSED_RUNTIME_PROBE.json`.

