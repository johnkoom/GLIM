# GLIM3 624 판정 - GLIM 문맥 삼항장

## 결론

**대박 엔진으로는 기각한다.**

다만 자연 BPC에서 진짜 초·중·종 구조가 빈도대 보존 셔플보다 우세한 신호는 3시드 모두 재현됐다. 이 신호는 학습 문장을 4배 늘리자 절반가량 줄었다. 따라서 GLIM 구조는 **소규모 데이터의 공유 편향**은 주지만, GLIM60의 약한 스케일링 기울기를 뒤집는 본체 법칙은 아니다.

## 출발점

1~623의 1차 결과가 동시에 허용하는 조건은 다음뿐이었다.

1. GLIM58은 의미 벡터가 아니라 충돌 없는 조립식 주소다.
2. Hamming 거리, 고정 성분 backoff, 독립 비트 출력은 죽었다.
3. 출력은 2,561-way joint 경쟁을 유지해야 한다.
4. 외부 기억은 hidden에 넣지 않고 마지막 logit/확률에서만 섞어야 한다.
5. 시간축은 로그 간격의 여러 반감기를 가져야 한다.
6. 진짜 GLIM 고유 이득이라면 동일 용량의 component-shuffle을 이겨야 한다.

정보론적으로 `phi`가 고정 어휘에서 일대일이므로 다음이 성립한다.

```text
H(Y | C, phi(X)) = H(Y | C, X)
```

따라서 비트 자체가 토큰 ID에 없던 예측정보를 만들 수는 없다. 가능한 이득은 구조 공유, OOV 조립, 계산비 절약뿐이다.

## 발명식

고정된 GLIM3-101의 문맥 상태 `h_t`를 힘장으로 보고, 후보 음절 `y`의 초·중·종을 순서대로 합성해 joint logit 잔차를 만들었다.

```text
u_C       = tanh(e_C(C_y))
u_CJ      = tanh(u_C + e_J(J_y) + u_C * e_J(J_y))
u_CJT     = tanh(u_CJ + e_T(T_y) + u_CJ * e_T(T_y))

logit(y)  = logit_101(y) + s * <q(h_t), u_CJT(y)>
p(y)      = softmax_joint(logit(y))
```

이 방식은 다음과 다르다.

- GLIM2_05: 독립 초·중·종 출력이 아니라 최종 joint softmax다.
- GLIM3_427P: 단순 `C+J+T` 합이 아니라 문맥 조건부 순서 합성이다.
- GLIM3_621: 비트를 고정 상태전이 프로그램으로 쓰지 않고 출력 직전의 문맥 조건부 potential로 쓴다.
- GLIM3_622: 고정 component count backoff가 아니라 연속 문맥 상태가 성분 효과를 선택한다.

## 네 팔 계약

| 팔 | 내용 |
|---|---|
| A | frozen GLIM3-101 |
| B | 진짜 초→중→종 문맥 삼항장 |
| C | 빈도대와 전체 tuple multiset을 보존한 셔플 삼항장 |
| D | 진짜 초+중+종 단순 가산장 |

B/C/D는 파라미터 수와 초기 파라미터가 같다. `scale=0`으로 시작해 step 0에는 모두 A와 정확히 같다. 외부 모델·외부 임베딩은 없다.

## 자살검사

```text
step0 true/control/additive max error = 0
true vs shuffle active difference     = 2.1187
triadic vs additive active difference = 0.4136
query gradient max                    = 0.1762
tuple multiset preserved              = true
```

구현 오류나 죽은 gradient로 판이 끝난 것은 아니다.

## 512-window 3시드 결과

각 시드는 서로 다른 비중첩 train/cal/test window와 초기화를 사용했다.

| 시드 | A | B | C | D | A-B | C-B | D-B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.58699 | 3.53127 | 3.54853 | 3.52812 | +0.05572 | +0.01726 | -0.00315 |
| 1 | 3.65492 | 3.60948 | 3.62088 | 3.61184 | +0.04545 | +0.01140 | +0.00236 |
| 2 | 3.60495 | 3.55388 | 3.56502 | 3.55146 | +0.05107 | +0.01113 | -0.00243 |
| 평균 | - | - | - | - | **+0.05074** | **+0.01327** | **-0.00107** |

시드 0의 paired-window bootstrap 95% CI:

```text
A-B  [0.04604, 0.06596]
C-B  [0.00593, 0.02834]
D-B  [-0.00908, 0.00287]
```

해석:

- 작은 추가 head 전체는 약 `0.05 BPC`를 벌었다.
- 그중 진짜 GLIM 구조가 셔플보다 번 몫은 약 `0.013 BPC`다.
- 새 삼항식은 옛 가산식과 사실상 동점이다.

## 4배 unique-window 기울기

train window를 512에서 2,048로 늘렸다.

```text
A = 3.58699
B = 3.48997
C = 3.49726
D = 3.49132

A-B = +0.09701   95% CI [0.09034, 0.10371]
C-B = +0.00729   95% CI [0.00012, 0.01478]
D-B = +0.00134   95% CI [-0.00213, 0.00473]
```

전체 잔차 head 이득은 `0.0507 -> 0.0970`으로 커졌지만, GLIM 구조 소유분은 `0.0133 -> 0.0073`으로 줄었다. 데이터가 늘수록 셔플 표현도 문맥 head를 통해 따라왔다.

## 무엇을 새로 알았나

### 1. GLIM 성분은 진짜 신호를 갖지만 엔진은 아니다

초·중·종 공유는 저데이터 정규화 효과가 있다. 그러나 이 효과는 스케일 기울기가 아니라 절편 이득이다. GLIM이 작은 모델/작은 데이터에서 강하고 데이터가 커질수록 Transformer 우위가 좁혀지는 기존 곡선과 같은 방향이다.

### 2. 의미는 좌표가 아니라 동역학이 만든다

58비트는 글자의 구조 좌표다. 의미·문법·기억은 그 좌표열을 누적해 다음 분포를 만드는 `F(h_t, phi(x_t))`에 생긴다. 624는 좌표의 조립 규칙만 더 정교하게 만들어도 본체의 스케일링 문제가 해결되지 않음을 직접 보였다.

### 3. 현재 증거가 허용하는 GLIM용 식

새 이름을 붙여 대박이라고 부를 수준은 아니다. 현재 가장 정직한 본선식은 다음 조합이다.

```text
h_(t+1) = ScalingDynamics_logtime(h_t, phi(x_t))

logit_t(y)
  = JointHead(h_t, y)
  + AREM_exact_residual(K_t, y)
  + optional_small_component_field(h_t, C_y, J_y, T_y)
```

- `ScalingDynamics`: 현재 증거상 xLSTM 계열이 가장 강하다.
- `logtime`: 61/104에서 확인된 로그 반감기 격자다.
- `JointHead`: 독립 비트/분해 출력이 아닌 공동 음절 경쟁이다.
- `AREM`: 실제 관측된 exact successor를 마지막 확률에서 갚는다.
- `component_field`: 저데이터 보정용이며 엔진 본체로 과장하지 않는다.

## 최종 판정

```text
GLIM3_624_KILL_AS_SCALING_ENGINE
GLIM3_624_PASS_SMALL_LOW_DATA_STRUCTURAL_PRIOR
```

GLIM58 위의 "뉴턴역학"은 비트 거리나 초중종 합성식 하나가 아니다. **문맥 상태 동역학이 본체이고 GLIM은 그 동역학에 들어가는 정확한 구조 좌표**다. 지금까지의 증거로는 xLSTM/log-time 같은 범용 동역학을 GLIM이 대체하지 못한다. GLIM 고유의 확실한 몫은 작은 데이터의 구조 공유, OOV 조립, 무테이블 주소, 그리고 장차 실제 bitwise 실행비를 줄이는 쪽이다.

## 산출물

- `GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_LOCAL.py`
- `GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_LOCAL.json`
- `GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_SEED1.json`
- `GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_SEED2.json`
- `GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_4X.json`

## 인접 문헌 경계

- xLSTM은 exponential gating과 matrix memory를 통해 긴 문맥 동역학과 스케일링을 강화한다: <https://arxiv.org/abs/2405.04517>
- Gated DeltaNet은 gated forgetting과 delta-rule memory가 상보적임을 보인다: <https://arxiv.org/abs/2412.06464>
- SCRIPT는 자모 조립만으로 의미를 대체하지 않고 semantic subword 표현과 문맥적으로 융합한다: <https://aclanthology.org/2026.findings-acl.104/>

624는 이 문헌들을 그대로 복제하지 않았다. 외부 semantic embedding 없이 frozen GLIM 문맥 상태를 semantic query로 쓰고, true-vs-shuffle 자연 BPC 소유권을 직접 물었다.
