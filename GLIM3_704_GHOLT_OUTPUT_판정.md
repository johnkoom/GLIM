# GLIM3-704 GHOLT Output-Only 판정

판정: `KILL_GHOLT_OUTPUT_SCREEN_GATE_FAIL`

동일 seed·schedule·data·parameter plate의 1000-step 결과는 다음과 같다.

| arm | heldout BPC | TRUE 대비 |
|---|---:|---:|
| TF | 5.480450 | +0.604764 |
| GI | 4.851165 | -0.024520 |
| TRUE | 4.875686 | 0 |
| TOKEN | 4.903267 | +0.027582 |
| SHUFFLE | 4.900039 | +0.024353 |

TRUE는 TOKEN/SHUFFLE보다 소폭 좋았으므로 canonical 부분주소 신호 자체는 재현됐다.
그러나 같은 rank·shape·용량의 GI가 TRUE보다 `0.024520 BPC` 좋다. 요구한
`GI-TRUE >= 0.15`와 ownership `>= 0.10`을 모두 크게 실패했다. full-run
TRUE/TF wall ratio도 `1.330177`로 `1.25` 제한을 넘었다.

기술 감사는 통과했다: 파라미터 차이 `0.004783%`, step0 output/logits와 future-prefix
오차 `0`, float32 reflection inverse 최대오차 `2.861e-6`, 외부 pretrained/weight/
embedding/teacher 사용 없음.

따라서 3시드·4배 데이터로 승격하지 않는다. reflection angle, rank, LR, 빈도 gate를
조정하지 않고 **완전 자유도 직교 재매개변수화 계열을 종료**한다. 이 계열은 GLIM
배열을 optimizer 좌표계에만 넣으므로 구조의 인과 이득이 작고, 예측 상태 자체를
GLIM 관계로 만들지 못한다.

근거 SHA256:

- code: `69216995257d568d8133828a78a580fb810859affebca9abd7973578f0a7c53d`
- TF+TRUE result: `b400c6c7e4120bba9e91dc4afd338cf0360fbe756cdecca9c01904a0e96c0801`
- controls result: `fbc07ed1d9a8c8e14d3c33d2c48f86634d4a13b575d658e65e052e3323b3de91`
