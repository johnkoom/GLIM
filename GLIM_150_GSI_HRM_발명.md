# GLIM 150 - GSI-HRM 발명서

## 한 줄

고정 mLSTM 행렬 하나에 모든 관계를 겹쳐 쓰지 않고, Fenwick 시간 계층마다
관계행렬과 **GLIM 주소 자기색인 행렬**을 함께 둔다.

## 수식

한글 음절 `x`의 초·중·종 조립주소를 곱셈 결합해 단위 주소를 만든다.

```text
a(x) = norm(r_cho(x) * r_jung(x) * r_jong(x))
```

시간 레벨 `l`의 두 상태는 다음과 같다.

```text
C_l = sum_s v_s a_s^T       # 관계 기억
A_l = sum_s a_s a_s^T       # 주소 자기색인
```

질의 `q=a(x_t)`가 들어오면 각 레벨이 그 주소를 실제로 포함하는지 먼저 잰다.

```text
r_l = C_l q
z_l = standardized(q^T A_l q)
lambda_l = softplus(MLP(z_l, log(1+n_l), l/L))
o_t = sum_l lambda_l r_l
```

`lambda`의 마지막 층은 0 초기화하고 `softplus(0.5413)=1`로 맞춘다. 따라서
스텝 0에는 모든 `lambda_l=1`이고 `sum_l C_l`이 기존 단일 행렬과 정확히
같다. 학습 중에만 주소가 실제로 들어 있는 시간 레벨을 골라 읽는다.

## 기존 판과 다른 점

- 126은 시간 레벨의 수명만 달리했다. 현재 질의 주소가 어느 레벨에 있는지
  검사하지 않았다.
- 149는 종성 구조별 고정 레인이었다. 문맥 길이에 따라 상태 수가 늘지 않았다.
- HOLA는 짧은 창의 학습된 q/k 캐시였다. 여기서는 충돌 없는 GLIM 조립주소가
  자기색인을 직접 만든다.
- 단순 log-linear attention은 질의만 보고 레벨 가중치를 정한다. GSI-HRM은
  `q^T A_l q`로 **질의와 저장 내용의 일치**를 본다.

## 첫 검증 계약

자연어 50M부터 태우지 않는다. 실제 11,172개 한글 조립주소를 쓰는 MQAR에서
T512로 학습하고 T4096, 512개 관계로 외삽한다.

```text
F: 고정 단일 관계행렬
S: Fenwick 계층 + 자기색인 값을 질의 사이에서 셔플한 대조
G: Fenwick 계층 + 진짜 GLIM 주소 자기색인
```

승격은 T4096 heavy에서 동시에 만족할 때만 한다.

```text
G accuracy - F accuracy >= 0.10
G accuracy - S accuracy >= 0.05
F CE - G CE >= 0.20 bit
F CE - S CE보다 G의 이득이 >= 0.10 bit
```

PASS 뒤에만 봉인 XL+Muon의 가운데 층에 0초기화 잔차로 이식하고 50M을 돈다.

## 주장 경계

이 프로브가 통과해도 GLIM 자연어 BPC, 의미 이해, 2G 기울기, 1.5를 증명하지
않는다. 먼저 고정 행렬 기억의 장거리 연상회상 병목을 이 수식이 실제로
해결하는지만 판정한다.
