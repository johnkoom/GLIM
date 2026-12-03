# GLIM3 693 TRSL 판정

## 결론

`KILL_AS_FAIR_TRANSFORMER_WIN__PROMOTE_LOW_RANK_ENGINEERING`

| arm | BPC | 1,000-step seconds |
|---|---:|---:|
| TF | 5.46164370 | 47.75 |
| TRUE | **4.84948444** | 195.47 |
| SHUFFLE | 4.86729193 | 193.73 |

- TF 대비 TRUE `+0.61215925 BPC`: 큰 품질 신호
- SHUFFLE 대비 TRUE `+0.01780748 BPC`: 실제 자모 배치 소유권 문턱 실패
- TRUE/TF wall-time ratio `4.093`: 동일 연산 승리 실패
- 파라미터 차이 `-0.3299%`, step0 exact, causal, finite 통과

68개 hard-routed temporal bank는 강하지만 현재 구현은 bank value 폭 120과 dense FFT로
연산을 과다 사용했다. 따라서 Transformer 격파나 GLIM 고유 엔진으로 승격하지 않는다.
다음 판은 bank 폭을 줄여 동일 wall-time/MAC에 맞추고, 같은 몸통의 GI(no partial
address) 대조로 조립식 부분주소 원리 자체의 인과를 분리해야 한다.

