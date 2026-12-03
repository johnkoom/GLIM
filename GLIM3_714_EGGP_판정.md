# GLIM3-714 EGGP 판정

판정: `KILL_EGGP_1M_GATE_FAIL`

| 팔 | raw sample BPC | exact grammar projected BPC | 투영 이득 |
|---|---:|---:|---:|
| TRUE | 5.351809 | **4.982767** | +0.369042 |
| SHUFFLE | 5.595228 | 5.167385 | +0.427843 |
| TOKEN | 5.526547 | 5.063326 | +0.463221 |
| TOKEN_BIGRAM | - | **4.972407** | - |

- TRUE는 SHUFFLE보다 `+0.184618 BPC` 좋아 canonical GLIM의 전체문자 소유 신호를 냈다.
- TRUE는 TOKEN보다 `+0.080558 BPC` 좋아졌지만 등록선 `+0.15`를 실패했다.
- TRUE는 token bigram보다 `0.010360 BPC` 나빠 `+0.10` 절대문턱을 실패했다.
- 합법 실행어 11,185개, trie 77,253노드, prefix-free·target membership·finite 통과.
- 최대 정규화 오차 `1.60e-14`, 외부 모델·weight·embedding·teacher·GPU 사용 없음.

따라서 714의 후보 수·표본·bit order·count threshold·smoothing을 조정하지 않고 종료한다.
다만 raw bitstream에 붙인 작은 잔차가 아니라, **합법 GLIM 언어가 전체 문자 질량에서
0.18 BPC를 직접 소유**한 첫 결과다. 다음 후보는 714 projection을 다시 튜닝하지 않고,
합법 언어를 처음부터 생성하는 최소 문법 automaton에서 강제 bit와 전수 leaf 열거를
없애는 별도 알고리즘만 허용한다.

근거:

- code: `GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT.py`
- code SHA256: `aa61e79471ca91b46234610a1ce7b6ca84b07e588bbe47bd1cacb8b99aa66d47`
- result: `GLIM3_714_EGGP_1M_AUDIT.json`
- result SHA256: `3995b27a0a6badf84229affa296667609ecf437690164265d3771db272f66172`

