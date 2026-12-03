# GLIM3 698 CLAC 판정

## 결론

`KILL_GLIM_CODA_ADAPTIVE_COMPUTE_PREFLIGHT`

10M train, cal/test 각 1M에서 order-4 계산을 25% 토큰에만 배분했다.

| route | test BPC | shallow 대비 이득 |
|---|---:|---:|
| TRUE 종성길이 | `4.57431` | `+0.30116` |
| SHUFFLE | `4.62448` | `+0.25098` |
| TOKEN | **`4.49011`** | **`+0.38535`** |
| FREQ | `4.60416` | `+0.27130` |

TRUE는 동일 frame-row 셔플을 `+0.05018 BPC` 이겼다. 따라서 GLIM 종성길이가
깊은 계산이 필요한 위치를 예측한다는 신호는 실제다. 그러나 exact token-ID route가
TRUE보다 `+0.08420 BPC` 우수했고, TRUE는 full-deep 이득의 `39.43%`만 유지해 등록한
50% 문턱도 실패했다.

종성길이는 유효한 약한 난이도 prior지만 초고성능 가변연산의 주주소는 아니다.
adaptive-depth/width/MoE로 확대하거나 budget·group 문턱을 조정하지 않는다.

## 감사

- train/cal/test 분리, finite, 25% route budget: PASS
- 빈도대 frame 셔플 row multiset 동일, 이동률 90% 이상: PASS
- 외부 모델·weight·embedding·teacher, GPU, 신경망 학습: 없음
- code SHA256: `c601abe2c66cd78b918829aa888f12d99aca3169e497e39c24aba094354c3c2e`
- result SHA256: `5e32b46f1e9ef3093a240a2fb85d9a237a9b5e44d085e14310a48a6c9d0fded7`
