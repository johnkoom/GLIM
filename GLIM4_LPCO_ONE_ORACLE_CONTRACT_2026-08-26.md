# GLIM4 LPCO 단일 oracle 계약

작성일: 2026-08-26  
이름: `LCC Posterior Compressibility Oracle (LPCO)`

## 단일 질문

```text
100M LCC가 실제로 학습한 64-bit context -> next-bit posterior 함수는
canonical GLIM에서 matched SHUFFLE/TOKEN보다 작은 공유 Boolean 회로로 일반화되는가?
```

GRB는 일반 다음비트 규칙을 배운 뒤 LCC miss에 접붙여 실패했다. LPCO는 새 자연모델이
아니라, LCC 장부가 이미 가진 조건부 posterior 자체를 key-disjoint하게 압축할 수 있는지
먼저 묻는다.

## 고정 자료

- TRUE: `GLIM4_LCC_TRUE_100M_PACKED_20260826.npz`
- SHUFFLE: `GLIM4_LCC_SHUFFLE_100M_PACKED_20260826.npz`
- TOKEN: `GLIM4_LCC_TOKEN_100M_PACKED_20260826.npz`
- 각 arm의 total bin: `2`, `3`, `4..5`, `6..10`, `11+`
- bin마다 row 81,920개를 seed로 균등추출
- 앞 65,536개 fit, 뒤 16,384개 heldout
- arm 사이 bin quota, 회로, 최적화, 평가식은 동일
- 자연 validation·fresh tail은 읽지 않는다.

## 고정 공유회로

입력은 LCC의 실제 raw 64-bit key다. feature 하나는 다음 중 하나의 parity다.

1. 64개 단일 bit
2. lag `1,2,3,5,8,13,21,34`의 모든 두-bit XOR
3. 길이 `3,5,8,13,21,34`인 모든 연속-window parity

연산은 `mask`, `AND`, `popcount`, parity뿐이다. 출력은 order20 backoff logit에 모든
parity coefficient를 더한 next-bit posterior다. 모델은 convex weighted logistic loss,
ridge `1e-6`, full-batch L-BFGS `50`회로 한 번만 fit한다. 폭·mask·ridge·반복수 재탐색은
하지 않는다.

## 평가

heldout row마다 checkpoint count 전체를 binomial 질량으로 사용한다. bin별 균등표본을
원래 row population으로 역가중해 100M train-table raw BPC 잠재량을 추정한다.

- `teacher_gain`: row별 LCC posterior가 order20보다 회수하는 BPC
- `circuit_gain`: 공유회로가 order20보다 회수하는 BPC
- `recovery`: `circuit_gain / teacher_gain`
- `ownership`: TRUE circuit gain - control circuit gain

row bootstrap 512회로 CI를 계산한다. 이는 자연 heldout BPC가 아니라 다음 자연실험을 열기
위한 train-table 구조 oracle이다.

## PASS 문

아래를 전부 만족할 때만 shared predictive brain 자연실험을 한 번 연다.

1. strict load, key split disjoint, count/bin, parity scalar-vector exact
2. TRUE `circuit_gain >= 0.05 raw BPC`, CI95 하한 `>0`
3. TRUE teacher recovery `>=25%`
4. TRUE-SHUFFLE ownership `>=0.01 BPC`, CI95 하한 `>0`
5. TRUE-TOKEN ownership `>=0.01 BPC`, CI95 하한 `>0`
6. 모든 확률·손실 finite, 자연 validation read `false`

하나라도 실패하면 `KILL_LCC_POSTERIOR_PARITY_CIRCUIT`다. mask 수·차수·ridge를 바꾼
후속판은 금지하고, shared-rule compression 기본가설을 다시 감사한다.

## 주장 경계

- PASS여도 Transformer/RWKV 우위, 자연 BPC, 속도, 에너지 승리가 아니다.
- FAIL은 모든 가능한 학습기를 반증하지 않는다. 다만 `raw64 low-order parity residual`
  계열과 GRB 인접 규칙확장은 닫는다.
- 외부 pretrained model/weight/embedding/teacher는 사용하지 않는다.

