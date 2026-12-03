# GLIM4-01 최종판정

## 결론

`PASS_GLIM4_01_EXECUTABLE_GRAMMAR_MODEL`

GLIM4-01은 가변 GLIM 실행어를 문자 ID나 hidden vector로 바꾸지 않고, bit stream 자체의
최근 64비트와 정수 zero/one counter로 다음 bit를 학습한다. 출력은 11,172 합법 한글과
13 special로 이루어진 prefix-free GLIM grammar 위에서 정확 정규화한다.

이 알고리즘은 2M에서 문자 bigram을 역전했고 40M까지 우위가 증가했다.

| train | TRUE projected BPC | sampled bigram | bigram-TRUE |
|---:|---:|---:|---:|
| 100K | 6.326414 | 5.785820 | -0.540594 |
| 400K | 5.421521 | 5.102070 | -0.319451 |
| 1M | 4.982767 | 4.972407 | -0.010360 |
| 2M | 4.796816 | 4.926082 | +0.129266 |
| 4M | 4.540922 | 4.902950 | +0.362028 |
| 10M | 4.204930 | 4.897559 | +0.692630 |
| 40M | 3.824234 | 4.840289 | +1.016055 |

40M 원시 bitflow 전체 200K도 TRUE `3.888265`, TOKEN `4.000916`, SHUFFLE `3.947927`,
token bigram `4.740827`이었다. exact grammar 고정 1,024표본은 TRUE `3.824234`, TOKEN
`3.987041`, SHUFFLE `3.909736`, sampled bigram `4.840289`였다.

## 완성 모델

- checkpoint: `GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_40M.npz`
- checkpoint bytes: `737,155,368`
- sparse contexts: `45,538,162`
- checkpoint SHA256: `c297f54d0deda71b5204583a23bd20dba70f4c22ae1680a85bdb54b2c93c0cf4`
- code SHA256: `4793aa07ed063504f24714165b33ab2455100ce1003a73fa9bdddd7052ec1634`
- result SHA256: `273f17387256712724b834d2acb8733b842bca88ea386a84a5705e943a0928ac`
- full table / sparse / strict-loaded BPC: 모두 `3.8882645478574647`, 오차 `0`.
- strict checkpoint key·dtype·shape·sorted uniqueness·finite·SHA: 통과.
- 외부 pretrained model/weight/embedding/teacher: 없음.

40M strict-loaded checkpoint 생성:

```text
sample: 나는 행성의 성공적인 가치를 돌린 지 이미 이룩하게 된 것이 아니라 자신들의 도움을 구체적인 차원 속에서 가장 무서운 일
greedy: 나는 그 자체가 되어 있다. 그러나 그 사람들이 있다. 그러나 그 사람들이 있다. 그러나 그 사람들이 있다. 그러나 그
```

모든 생성문자는 합법 GLIM grammar에 속했고 정규화 최대오차는 `2.09e-14`였다.

## 실패해 닫은 인접축

- hard binary recurrence / XNOR tape router
- GLIM64 field convolution / recurrent bit lattice
- sequential jamo neural output
- analogical XOR transport / cross-frame structural resonance
- predictive `128->64` bilinear metric
- persistent cho/jung/jong role tapes: 부모 대비 `+0.009777 BPC`
- fixed 128-bit suffix: 10M 부모 대비 `+0.047989`, TOKEN 쪽 이득이 더 큼

## 주장 경계

GLIM4-01은 직접 bitflow 학습·완성 checkpoint·자연어 생성·다점 스케일을 통과했다.
그러나 Transformer를 이겼다는 비교는 아직 없고 greedy 장기생성은 반복된다. 따라서
`Transformer victory`나 범용 super algorithm으로 부르지 않는다.

GLIM4-02로 번호를 넘기지 않는다. 02는 알고리즘과 모델이 모두 전면 교체된 별도 발명일
때만 연다.

