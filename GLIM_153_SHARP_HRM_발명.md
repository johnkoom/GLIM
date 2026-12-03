# GLIM 153 - SHARP-HRM

## 이름

`Surprise-weighted Hierarchical Addressed Residual Probability Memory`

## 실패에서 바로 나온 수식

150은 장거리 합성 회상을 크게 이겼지만, 151의 표면주소와 152의 signed
문맥유사도는 자연어에서 거의 0이었다. 반면 623은 기억을 hidden에 붓지 않고
마지막 `log probability` 잔차로 더했을 때 살았다. 153은 이 둘만 결합한다.

과거 위치 `s`의 본체 오답 정도를

```text
a_s = 1 + softplus(rho) * relu(-log2 p_body(y_s|h_s) - 2)
```

로 두고, 현재 문맥과 과거 문맥의 양의 커널을

```text
kappa(t,s) = exp(beta * (cos(P h_t, P h_s) - 1)) * S_phi(x_t,x_s)
```

로 둔다. `S_phi`는 초성, 중성, 종성, full-token 일치의 비음수 가중합이다.
문맥의 Fenwick level `l`마다 다음의 본체-prior 사후분포를 만든다.

```text
n_l(y) = sum_{s in l} kappa(t,s) a_s 1[y_s=y]

p_l(y) = (alpha p_body(y|h_t) + n_l(y))
         / (alpha + sum_y n_l(y))
```

정규화에서 후보 전체에 공통인 항은 joint softmax에서 소거되므로 실제 잔차는

```text
Delta_l(y) = log1p(n_l(y) / (alpha p_body(y|h_t)))

logit_153(y) = logit_body(y)
             + lambda sum_l softplus(g_l) Delta_l(y)
```

다. `lambda=0`에서 시작하므로 step 0은 봉인 본체와 정확히 같다.

## 왜 152와 다른가

- 152는 signed cosine 합을 바로 logit에 넣어 음의 유사 사건도 반대 증거로
  사용했다. 153은 양의 커널과 확률 사후분포다.
- 모든 관측을 똑같이 저장하지 않고 본체가 놀란 사건을 더 크게 저장한다.
- body prior를 빼는 log-ratio라 이미 아는 고빈도 통계를 중복해서 배우지 않는다.
- hidden residual이 아니라 623에서 살아남은 마지막 joint-logit 잔차다.

## 네 팔

```text
A = frozen sealed XL136 body
B = semantic-context SHARP, no GLIM structure
D = semantic-context x true cho/jung/jong SHARP
E = semantic-context x frequency-matched shuffled components SHARP
```

모든 head의 파라미터 수, 초기값, 배치, 평가창은 같다.

## 승격선

```text
D-A >= 0.050 BPC
D-B >= 0.020 BPC
D-E >= 0.020 BPC
```

셋을 모두 통과할 때만 joint 50M을 연다. 그 전에는 초고성능, 의미 이해,
Transformer slope, 2G, BPC 1.5를 주장하지 않는다.
