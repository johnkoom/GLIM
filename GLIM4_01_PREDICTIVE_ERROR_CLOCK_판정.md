# GLIM4-01 Predictive Error Clock 판정

## 결론

`KILL_PREDICTIVE_ERROR_CLOCK_GATE_FAIL`

오류시계의 시간압축과 예측효과는 컸지만 GLIM 소유가 아니었다. 같은 장치가
SHUFFLE/TOKEN에서 더 크게 좋아졌으므로 이 정확한 후보는 종료한다.

| 팔 | base BPC | EVENT BPC | RAW BPC | EVENT-base | EVENT-RAW | error rate | 8-event span 중앙값 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TRUE | 6.006301 | 5.527882 | 5.950403 | +0.478419 | +0.422521 | 0.096230 | 70 bits |
| SHUFFLE | 6.350531 | 5.738720 | 6.243876 | +0.611811 | +0.505156 | 0.095359 | 70 bits |
| TOKEN | 6.540719 | 5.834510 | 6.426095 | +0.706209 | +0.591585 | 0.089293 | 75 bits |

TRUE의 EVENT-RAW 이득은 SHUFFLE보다 `-0.082635`, TOKEN보다 `-0.169064 BPC`였다.
복원오류 0, 동일 `2^18` weight, codeword-length multiset, 완전이동 control, finite는 모두
통과했다.

## 전체 실패사 재판정

통과한 것은 `b=h XOR e`의 정확성, 오류율 약 9.6%, 8칸이 raw 70비트를 덮는
시간확장이다. 실패한 것은 핵심인 canonical GLIM 인과성이다.

원인은 오류가 GLIM 관계가 아니라 일반 예측기의 실패로 정의됐기 때문이다. phase를
붙여도 상위 상태가 배우는 것은 “어떤 부호체계에서 예측기가 자주 틀리는가”다. 이는
607~627의 generic associative memory, 701/704의 generic recurrence, XNOR successor와
resonance/pointer 계열이 보인 패턴과 같다. GLIM은 입력 표식에 남았지만 상태전이 법칙을
소유하지 못했다.

따라서 history/hash/학습률/order를 바꾸거나 order64에 다시 붙이지 않는다. 오류시계는
범용 압축 보조기일 수 있으나 GLIM 핵심 알고리즘은 아니다.

## 다음 단일 가설의 조건

다음 상태전이는 예측오류·빈도·정확문맥이 아니라 canonical GLIM 부분연산 자체가
발생시켜야 한다. TOKEN 재부호화로 같은 전이를 만들 수 없는 이유, 전체 적용질량,
동예산 flat state 우위, 기존 delta/장부/포인터로 환원되지 않는 상태변수를 수식으로 먼저
확정하기 전에는 다음 실험을 열지 않는다.

광의의 prediction-error hierarchy와 update skipping은 기존 predictive coding,
HM-RNN, Skip-RNN 계보와 겹치므로 새 원리로 주장하지 않는다.

## 근거

- code: `GLIM4_01_PREDICTIVE_ERROR_CLOCK_GATE.py`
- preregistration: `GLIM4_01_PREDICTIVE_ERROR_CLOCK_사전설계.md`
- result: `GLIM4_01_PREDICTIVE_ERROR_CLOCK_10M.json`
- code SHA256: `d9cb083272da4cf91176dc5e113ee371b7880da8cafa6f373c10df775dc51bd1`
- preregistration SHA256: `26643bcb2f6e986e1a0f0f4ec083dfc9a978159346d4a49e14dc938bf52d45be`
- corpus SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- external overlap: <https://arxiv.org/abs/1609.01704>, <https://arxiv.org/abs/1708.06834>
