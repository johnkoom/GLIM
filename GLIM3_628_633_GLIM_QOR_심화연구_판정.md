# GLIM-QOR 심화연구 판정

## 이름

```text
GLIM-QOR
GLIM Quotient-Operator Residual
글림 몫-작용자 잔차
```

628에서 GLIM 비트열을 고정 작용자로 바꿨고, 629~630에서 실제 이득의 최소 충분 통계가 종성 payload 길이 등가류라는 것이 드러났다. 632는 이 구조의 어느 부분이 필요한지 절제했고, 633은 닫힌형 몫확률 보정식을 시험했다.

## 현재 최소 승자: QOR-O

```text
QOR-O = output-only GLIM-QOR
```

GLIM58에서 고정 몫을 뽑는다.

\[
\pi(y)=\text{jong-payload-length}(\phi(y))
\]

각 몫에 학습 불가능한 고정 직교작용자 \(R_k\)를 배정하고, 문맥 상태에서 두 저차원 벡터를 만든다.

\[
q_t=\operatorname{norm}(\tanh W_qh_t),\qquad
v_t=\operatorname{norm}(\tanh W_vh_t)
\]

최종 joint-token logit에 다음 잔차만 더한다.

\[
\Delta \ell_t(y)
=\frac{\alpha}{\sqrt{Ld}}
\sum_{j=1}^{L}q_{t,j}^{\mathsf T}
\left(R_{\pi(y),j}-\bar R_j\right)v_{t,j}
\]

\[
\ell_t(y)=\ell_{0,t}(y)+\Delta\ell_t(y)
\]

\(\alpha\)는 정확히 0으로 초기화한다. 따라서 step 0은 본체와 완전히 동일하다.

## 정확한 성질

같은 몫의 두 음절 \(y,z\)에는 같은 잔차가 붙는다.

\[
\pi(y)=\pi(z)\Rightarrow
\ell_t(y)-\ell_t(z)=\ell_{0,t}(y)-\ell_{0,t}(z)
\]

따라서 QOR-O는 다음을 동시에 만족한다.

1. 음절 joint softmax를 분해하지 않는다.
2. 몫 내부에서 본체가 학습한 음절 순위와 odds를 정확히 보존한다.
3. 몫 사이의 확률질량만 문맥에 따라 재배분한다.
4. 학습 가능한 어휘표가 없다.
5. 같은 구조 몫의 희귀 음절이 통계력을 공유한다.

확률적으로는 base LM에 GLIM 몫별 지수기울기를 곱하는 형태다.

\[
P_{QOR}(y\mid h)\propto
P_0(y\mid h)\exp s_h(\pi(y))
\]

## 632 절제 결과

3시드, frozen GLIM3-101, 동일 50M 시험 계약이다.

| 팔 | A 대비 BPC 이득 평균 ± 표준편차 |
|---|---:|
| 종성길이 상대 QOR | +0.02464 ± 0.00243 |
| 종성길이 matched shuffle | +0.01664 ± 0.00180 |
| **종성길이 QOR-O** | **+0.02864 ± 0.00101** |
| 단순 선형 몫헤드 | **-0.01198 ± 0.00211** |
| 정적 이전→다음 몫표 | +0.02522 ± 0.00215 |
| 받침 유무 상대 QOR | +0.02633 ± 0.00095 |
| 정확한 종성 비트열 상대 QOR | +0.02489 ± 0.00140 |
| 정확한 종성 비트열 shuffle | +0.01364 ± 0.00316 |

GLIM 소유권:

```text
true 종성길이 - matched shuffle = +0.00800 BPC 평균
시드별 = +0.00640 / +0.00535 / +0.01225
세 시드의 paired-window CI 하한이 모두 0보다 큼
```

정확한 종성 bit word도 shuffle보다 세 시드 모두 이겼다.

```text
true word - matched shuffle = +0.01125 BPC 평균
```

## 632가 없앤 것

### 현재 글자의 상대작용

기존식은 \(R_{\pi(x_t)}^{\mathsf T}R_{\pi(y)}\) 상대작용을 사용했다. 이를 제거하자 3시드 모두 좋아졌다.

```text
QOR-O - 상대 QOR = +0.00399 BPC 평균
```

문맥 상태 \(h_t\)가 이미 현재 글자와 역사를 담고 있으므로 현재 몫을 다시 곱하면 중복 조건화가 된다.

### 높은 몫 해상도

정확한 종성 비트열은 길이보다 낫지 않았다. 반대로 받침 유무 두 갈래만으로도 거의 전부 남았다. 현재 신호의 본질은 개별 글자의 형상거리가 아니라 한국어의 받침 경계와 형태 전이일 가능성이 높다.

### 자유 선형 몫헤드

문맥에서 14개 그룹 logit을 직접 예측하는 선형헤드는 세 시드 모두 본체보다 나빠졌다. QOR의 고정 직교 feature, 정규화된 bilinear score, 단일 zero gate가 강한 규제로 작동한다.

## 633: 정확한 몫확률 보정

QOR에서 다음 닫힌식을 유도했다.

\[
\ell(y)=\ell_0(y)+\lambda\left[
\log r(\pi(y)\mid h)-
\operatorname{LSE}_{z:\pi(z)=\pi(y)}\ell_0(z)
\right]
\]

\(\lambda=1\)이면 예측한 몫분포 \(r\)를 정확히 설치하면서 몫 내부 odds를 보존한다. self-test에서 몫확률 오차 `5.96e-8`, 내부 log-odds 오차 `1.49e-7`, step-0 오차 `0`을 확인했다.

하지만 첫 등록 시드에서는 다음이었다.

```text
base                         3.67322
QOR-M 종성길이              3.65125  gain +0.02197
QOR-M 길이 shuffle          3.66032  ownership +0.00907
QOR-O 종성길이              3.64627  gain +0.02695
QOR-M - QOR-O               -0.00498
paired CI                   [-0.01016, +0.00029]
```

QOR-M도 GLIM 몫 배치 신호는 잡았지만 QOR-O를 이기지 못했다. 통계적으로 확정 패배까지는 아니나 추가 3시드 승격 근거가 없어 `PARK`다. 자유 몫예측기가 과적합하고 QOR-O의 고정 작용자가 더 좋은 규제기라는 해석이 현재 증거에 가장 맞는다.

## 현재 알고리즘 판정

```text
GLIM-QOR family: PASS
QOR-O output-only variant: CURRENT WINNER
relative current-token action: REMOVE
exact word quotient: REMOVE
naive linear quotient head: KILL
QOR-M exact marginal variant: PARK
```

이것은 새 LM 몸체나 의미 엔진이 아니다. 강한 본체가 만든 음절별 조건부분포를 보존하면서 GLIM 조립구조가 알려주는 형태 몫 사이의 확률질량만 보정하는 **안전한 구조 부스터**다.

## 아직 남은 정확한 구멍

632에서 상대 QOR의 true-vs-shuffle 소유권은 3시드로 닫았지만, 최고형인 QOR-O 자체에는 matched shuffle 팔이 없었다. 따라서 다음 한 판은 고정되어 있다.

```text
634
A base
B QOR-O true jong length
C QOR-O matched shuffled jong length
D QOR-O true coda presence
E QOR-O matched shuffled presence
F QOR-O true exact jong word
G QOR-O matched shuffled word
3 seeds
```

634에서 B-C와 D-E가 살아야 QOR-O를 GLIM 고유 알고리즘으로 확정할 수 있다. 죽으면 QOR-O의 +0.0286은 GLIM이 아니라 고정 저차원 출력 규제의 이득이다.

## 증거 파일

- `GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL.py`
- `GLIM3_629_CAYLEY_STRUCTURE_ABLATION_LOCAL.py`
- `GLIM3_630_LENGTH_ROLE_OWNERSHIP_LOCAL.py`
- `GLIM3_632_GLIM_QOR_MECHANISM_LOCAL.py`
- `GLIM3_632_GLIM_QOR_MECHANISM_LOCAL.json`
- `GLIM3_632_GLIM_QOR_MECHANISM_SEED2.json`
- `GLIM3_632_GLIM_QOR_MECHANISM_SEED3.json`
- `GLIM3_633_GLIM_QOR_MARGINAL_LOCAL.py`
- `GLIM3_633_GLIM_QOR_MARGINAL_LOCAL.json`
