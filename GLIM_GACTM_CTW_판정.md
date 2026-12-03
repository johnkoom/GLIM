# GLIM GACTM CTW 판정

판정: `KILL_GACTM_1M_GATE_FAIL`

| 팔 | 1M/200K BPC |
|---|---:|
| TOKEN_BIGRAM | **4.872297** |
| TRUE | 5.553920 |
| TOKEN | 5.681593 |
| SHUFFLE | 5.737738 |

- TRUE는 SHUFFLE보다 `+0.183819 BPC` 좋아 canonical GLIM 소유 신호를 재현했다.
- TRUE는 TOKEN보다 `+0.127674 BPC` 좋았지만 등록선 `+0.15`에 미달했다.
- TRUE는 token bigram보다 `0.681623 BPC` 나빠 절대성능 문턱을 크게 실패했다.
- 240 grammar states, 59 choice states, depth 16, 팔당 7,733,189-node 완전 CTW로
  용량을 맞췄다. finite·확률범위·step0·합법언어 정규화·provenance는 통과했다.
- 외부 pretrained model·weight·embedding·teacher와 GPU는 사용하지 않았다.

## 원인 경계

최소 right-language DAG는 합법 suffix가 같은 prefix를 77,253 trie node에서 240
state로 합친다. 이 몫은 **문법적으로** 정확하지만, 같은 합법 suffix를 가진 prefix가
다음글자 통계까지 같다는 뜻은 아니다. branch history CTW가 일부 lexical 차이를
복원했지만 token bigram 수준의 이전글자 정보를 보존하지 못했다.

따라서 depth·prior·CTW state 수를 조정하지 않는다. prefix별 residual을 다시 열면
최소 DAG를 원래 trie/token 상태로 되돌리는 것이며, 711 predictive tree와 기존
부분주소·head/tail 계열을 반복한다. GACTM은 **100배급 후보 scoring 구조**로는 유효하지만
Transformer를 BPC로 이기는 GLIM 몸통으로 승격하지 않는다.

근거:

- code: `GLIM_GACTM_CTW_1M_AUDIT.py`
- code SHA256: `ddffe090a1e01f4d91951bcb8405c96bd511852a93c76bd3c177150972b13fa1`
- result: `GLIM_GACTM_CTW_1M_AUDIT.json`
- result SHA256: `3d2ade26bab836a4c9c106faf528fed8ca70c9febbe29d7ff1d098d2dd264d76`
