# GLIM4_SNN 관계상태 50M 사전등록

작성일: 2026-08-28  
상태: `READY_FOR_CODE_SELFTEST_APPROVAL__NO_CODE_NO_GPU`

## 1. 지시 잠금

```text
목표:
  GLIM 프로그램 입력을 쓰는 SNN 본체가 같은 약 102.18M 파라미터·데이터 계약의
  Transformer를 50M, 이후 100M과 200M 학습 문자에서 각각 이긴다.

반드시 지킬 것:
  50M부터 순차 판정한다.
  GLIM 합법 공동출력과 입력 조립 구조를 유지한다.
  파라미터·데이터·검증·학습량을 Transformer와 맞춘다.
  BPC, 속도, 메모리, 전력을 별도 판정한다.

하면 안 되는 것:
  PLSB/GRBE의 폭·LR·decay·threshold·seed만 바꿔 재실행하지 않는다.
  외부 pretrained weight, embedding, teacher를 쓰지 않는다.
  GPU index 0을 쓰지 않는다.
  50M 실패 뒤 자동 수리·튜닝·100M 실행을 하지 않는다.

이번에 허가된 범위:
  종이 설계와 무GPU 사전감사만 완료했다. 코드·학습·GPU는 아직 허가되지 않았다.
```

## 2. 기존 성공에서 보존할 원인

1. PLSB는 문자 임베딩이나 RWKV/GRU 없이 지속 스파이크 상태로 81 choice-event를
   건너 미관측 초·중성 조립을 수행했다. 성공 원인은 spike라는 이름이 아니라
   실제 정보 운반과 canonical 조립이었다.
2. GLIM129 xLSTM은 약 102.18M 파라미터의 matched Transformer보다 50M/100M/200M에서
   각각 `0.192320/0.094531/0.026751 BPC` 좋았다. 성공 원인은 key-value 관계 상태와
   query 선택 읽기였다.
3. log-time 좌표는 여러 규모와 시드에서 중간 시간척도를 복구했다.
4. vanilla binary LIF는 자연언어에서 정보손실과 상태 붕괴가 있었으므로 그대로 확대하지
   않는다. signed elastic spike는 정보손실을 줄이기 위한 후보일 뿐, 우위는 직접 검증한다.

## 3. 후보 하나

이름: `GLIM4_SNN Relational Boundary State`  
분류: 새 GLIM 의미대수 아님. `일반 spiking predictive engine + GLIM compiler` 후보.

GLIM choice-event는 문자 내부의 고정 프로그램 회로에서 처리하고 문자 경계에서만
signed sparse macro-event `e_t`를 낸다. 장기 상태는 additive LIF 벡터가 아니라
주소와 내용을 분리한 감쇠 관계행렬이다.

### 여섯 식

```text
State:
  S_t = {C_t^r, n_t^r, F_t^r}_{r=1..R} + boundary membrane/adaptation

Write(address, value):
  k_t^r = Spike_alpha(K_r e_t)
  v_t^r = Spike_alpha(V_r e_t)
  C_t^r = f_t^r C_(t-1)^r + g_t^r k_t^r (v_t^r)^T
  n_t^r = f_t^r n_(t-1)^r + g_t^r k_t^r

Compose(S_A, S_B):
  F_AB = F_B * F_A
  C_AB = F_B * C_A + C_B
  n_AB = F_B * n_A + n_B

Read(query, state):
  q_t^r = Spike_alpha(Q_r e_t)
  h_t^r = (q_t^r)^T C_t^r / max(|(q_t^r)^T n_t^r|, epsilon)

Credit:
  full surrogate BPTT로 next-character loss를 K/V/Q, log-time, spike amplitude에 전달한다.
  국소학습·생물학적 credit은 이번 성능 목표의 주장이 아니다.

LegalOutput:
  GLIM 240-state/59-choice prefix-free program에서 forced transition은 확률 1,
  choice transition만 logit을 받아 11,185개 합법 문자의 공동분포를 만든다.
```

signed spike는 `{-alpha, 0, +alpha}`이며 `alpha`는 층별 학습값이다. firing-rate 제약은
성능 손실을 숨기는 목적함수가 아니라 별도 관측값으로 둔다.

## 4. 과거 실패와의 환원 감사

```text
가장 가까운 성공:
  GLIM129 xLSTM 관계행렬, PLSB 장거리 spike transport, log-time.

가장 가까운 실패:
  GRBE additive LIF state, BITPS linear superposition, vanilla GLIM31 LIF.

같은 부분:
  관계행렬은 mLSTM/linear-attention 계열이고 signed spike는 일반 SNN 부품이다.

비동형 차이:
  GRBE처럼 anonymous source를 한 벡터에 더하지 않고 k-v 외적으로 쓴 뒤 현재 q로 읽는다.
  문자 내부 choice clock과 장기 boundary clock을 분리한다.

주장 경계:
  GLIM 고유 의미기관으로 세지 않는다. TRUE 대 SHUFFLE/TOKEN 차이는 compiler 소유분만
  별도로 기록한다. 현재 GPU에서 속도·전력 우위를 예상하거나 주장하지 않는다.
```

BITPS/Mobius-Dual의 고정작은 상태 용량 한계는 남는다. 이 후보를 새로운 무한 관계압축법으로
부르지 않는다. 이번 목표는 기존에 50/100/200M 절대 BPC를 이긴 관계몸통을 spike-driven으로
바꿔도 그 승리를 유지하는지다.

## 5. 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM은 의미주소가 아니라 prefix-free 한글 조립 프로그램으로 사용한다.

형식 계약:
  legal mass 1, query-before-observe, 문자경계 장기갱신, 고정크기 상태,
  Compose 등식과 strict reload를 검사한다.

공학 경로:
  우선 품질만 판정한다. 같은 RTX에서 wall-time/peak-memory/firing-rate를 실측하되
  event count를 전력으로 환산하지 않는다.

generic 부분:
  relation matrix, surrogate BPTT, signed spikes, log decay.

GLIM 고유분:
  legal execution, 부분조립, OOV와 TRUE-vs-SHUFFLE/TOKEN interaction.

미확인 주장:
  50M 자연 BPC, 100/200M 유지, GPU 속도, 에너지, GLIM 의미 소유권.
```

## 6. 단계별 문턱

### 단계 A: 코드 + CPU self-test

실행 전 새 승인이 필요하다.

```text
예정 파일:
  D:\글림파일들\GLIM4_SNN_RELATIONAL_BOUNDARY_50M_LOCAL.py
  D:\글림파일들\GLIM4_SNN_RELATIONAL_BOUNDARY_CONTRACT_2026-08-28.md

예정 명령:
  D:\글림파일들\.python312\python.exe -X utf8 D:\글림파일들\GLIM4_SNN_RELATIONAL_BOUNDARY_50M_LOCAL.py --self-test

예상 시간:
  5분 이내

GPU:
  사용 안 함

산출물:
  D:\글림파일들\GLIM4_SNN_RELATIONAL_BOUNDARY_SELFTEST.json
```

전부 통과해야 다음 GPU smoke를 별도 사전등록한다.

- `S(A++B)=Compose(S(A),S(B))` 최대오차 `<=1e-6`
- address/content/query 제거 각각 read를 바꿈
- query-before-observe 누출 `0`
- legal mass 최대오차 `<=1e-10`
- state/logit finite, single/batch 오차 `<=1e-6`
- 약 102.18M 파라미터 matched 가능, 문자 lookup/외부 weight/teacher `0`

하나라도 실패하면 `SEALED_FAIL`이며 GPU smoke를 열지 않는다.

### 단계 B 이후

단계 A 통과 뒤에만 GPU index 1의 짧은 matched smoke를 새 승인받는다. 50M 본판의 최종
품질문은 다음이다.

```text
SNN50 BPC <= 3.148120  (matched TF50 3.158120보다 최소 0.010 우위)
```

50M 실패 시 자동 튜닝·100M 실행은 금지한다. 50M 통과 뒤 100M, 그 뒤 200M을 각각 새로
승인받으며 최종 문턱은 각 matched Transformer보다 최소 `0.010 BPC` 낮은 값이다.

## 7. 가장 싼 반증

CPU self-test에서 관계 절제가 반응하지 않거나 Compose가 맞지 않으면 이 후보는 GRBE/BITPS의
재표기다. 그 경우 코드 구조를 수리하거나 spike 노브를 돌리지 않고 종료한다.

## 8. 외부 참고

- SpikeLM, ICML 2024: https://openreview.net/pdf/c575e5ef699907c2d6d4bcbc847d155f331f9001.pdf
- SpikingBrain v4, 2026: https://arxiv.org/abs/2509.05276
