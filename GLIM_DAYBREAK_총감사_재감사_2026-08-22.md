# GLIM1 총감사 - Daybreak 재감사

작성일: 2026-08-22  
범위: 기존 23쪽 총감사, `GLIM_001_600_귀납총분석_2026-08-15.md`, 증거 인덱스 834건, GLIM61-148 코드/결과/판정, 인접 1차 문헌  
목적: 기존 결론을 방어하지 않고, 틀린 귀속을 걷어낸 뒤 아직 비어 있는 실험 칸을 찾는다.

## 최종 판정

기존 총감사의 큰 방향은 절반 맞고 절반은 과했다.

- 맞음: GLIM58의 고정 해밍거리는 의미공간이 아니다.
- 맞음: 시간축 로그 재파라미터화, joint 음절 출력, query 가능한 행렬 기억은 실제 양성 근거가 있다.
- 맞음: exact memory는 본체보다 final-logit 보조기로 쓸 때 안전했다.
- 틀림: GLIM58은 정보 손실 코드가 아니다. 11,172 음절에서 충돌 0이므로 정보는 보존된다.
- 과장: rank 37이 Transformer 대비 약한 기울기의 원인이라는 인과는 증명되지 않았다.
- 과장: rare entropy가 낮다는 사실만으로 꼬리 일반화를 이겼다고 말할 수 없다.
- 오독: GLIM3 634는 문맥 부분주소를 검정하지 않았다. 현재 GLIM148이 그 첫 깨끗한 판이다.

따라서 GLIM의 현재 위치는 다음과 같다.

> GLIM58은 의미벡터가 아니라 비선형 역복원이 가능한 충돌 없는 구조 주소다.  
> 성능 본체는 문맥 관계를 쓰고 읽는 동역학이며, GLIM 고유 이득은 부분주소 공유, OOV 조립, 저장/연산에서만 주장할 수 있다.

## 1. 증거 재분류

증거 인덱스에는 834개 레코드가 있고, GLIM3 001-600에서 직접 사용된 번호는 461개다. 접미사 실험, 구조 자살검사, 합성 프로브, 사전 차단, 코드만 있는 항목까지 포함되어 있다. 따라서 “600번 넘게 실험했다”는 연구 계보 설명은 맞지만, “600개의 독립 자연언어 50M 학습이 실패했다”는 뜻은 아니다.

판정은 네 등급으로 다시 나눠야 한다.

1. 자연 LM heldout BPC: 성능 근거.
2. 자연 데이터의 소유권 대조: GLIM 고유성 근거.
3. 합성/구조 프로브: 구현 가능성 근거.
4. 코드/사전감사/조기중단: 효능 근거가 아님.

수백 번 탐색 뒤 선택한 단일시드 최고값에는 winner's curse가 생긴다. 작은 이득은 학습시드 반복이 없으면 확정값으로 쓰지 않는다. 창 bootstrap은 평가 샘플 오차만 줄이며 학습시드 불확실성을 대신하지 못한다.

## 2. 기존 총감사에서 반드시 고칠 문장

### 정정 1 - “GLIM58은 정보 손실 선형사영”은 틀림

기존 감사가 확인한 식은 맞다.

```text
X = F A
```

`F`는 초중종 one-hot, `X`는 GLIM58 코드다. `F = X B`를 선형 최소제곱으로 정확히 복원할 수 없다는 결과도 맞다. 그러나 GLIM58은 11,172 음절에서 충돌이 0이다. 따라서 코드북 위에서는 정확한 역함수 `F = g(X)`가 존재한다.

정확한 표현은 다음이다.

```text
정보 손실: 없음
선형 역복원: 불가능
선형 입력 임베딩의 자유도: 제한됨
비선형/lookup 역복원: 가능
```

rank 37은 37비트의 정보만 남았다는 뜻이 아니다. 유한한 11,172개 점은 1차원에서도 서로 다른 실수로 부호화할 수 있다. rank는 첫 선형 사영이 만드는 임베딩 부분공간의 제약이지, 전체 비선형 모델의 하드 정보상한이 아니다.

### 정정 2 - “rank 37이 기울기 패배의 원인”은 미증명

v43/v44의 50/100/200/400M 곡선과 GLIM129의 50/100/200M 곡선은 GLIM 계열의 절대 우세가 데이터와 함께 줄어드는 현상을 재현했다. 그러나 그 원인이 입력 rank라는 개입 실험은 없다.

오히려 다음 사실이 원인 귀속을 막는다.

- GLIM619는 입력 rank를 512까지 올렸지만 1,000-step 이득이 `B-A=+0.0287`, true-vs-shuffle이 약 `+0.0043`뿐이었다.
- GLIM118의 token residual은 표현 자유도를 열었지만 기울기 gate를 못 넘었다.
- GLIM129는 몸체, 위치표현, output tying, FFN 비율이 서로 다른 두 모델 비교다.
- 각 규모 1 epoch이므로 데이터량과 학습 compute가 함께 늘며, 모델별 수렴 속도가 slope에 섞인다.

따라서 논문 문장은 “저랭크 구조 prior가 원인이다”가 아니라 “저랭크 구조 prior가 가능한 설명 중 하나이며, 관측 곡선만으로 인과를 분리하지 못했다”가 맞다.

### 정정 3 - “442M에서 역전”은 실측이 아니라 외삽

v43/v44에서 400M의 실제 격차는 GLIM 우세 `+0.0250 BPC`였다. 442M은 네 점에 직선을 맞춘 교차 추정치다. 442M에서 직접 학습해 역전을 관측한 것이 아니다.

표기는 다음처럼 제한한다.

> v43/v44의 4점 선형 회귀는 약 442M 부근 교차를 예측했다. 이는 해당 레시피의 외삽이며 실측 교차점이나 보편 스케일 법칙이 아니다.

### 정정 4 - rare entropy는 꼬리 성능이 아님

GLIM44의 rare 지표는 200M 빈도로 고정한 희귀 음절 100개를 `[PAD, rare]` 뒤에 넣고 다음 분포의 entropy를 잰 값이다. 정답 다음 글자가 없는 confidence 측정이다.

낮은 entropy는 더 자신 있다는 뜻이지 더 정확하다는 뜻이 아니다. 과신한 오답도 entropy는 낮다. 따라서 400M에서 `3.8671 < 4.3186`만으로 “GLIM이 꼬리 일반화를 이겼다”고 쓸 수 없다. 고정 rare/OOV 시험지의 target CE, top-k, calibration error가 필요하다.

### 정정 5 - GLIM634는 문맥 부분주소 판이 아님

`GLIM3_634_XLSTM_QOR_OUTPUT_OWNERSHIP_LOCAL.py`는 `previous`를 head에 넘기지만, 실제 `OutputOnlyQORHead.forward`는 `del token_ids`로 이를 버린다. 검정된 것은 후보 출력 음절의 종성 그룹 잔차다.

- 634 총 이득: `+0.01743 BPC`
- true-vs-shuffle GLIM 소유분: `+0.00487 BPC`
- 의미: 작은 candidate-output 형태 prior
- 의미하지 않음: `(이전 종성, 현재 문맥)` 부분주소 기억

`GLIM148`은 실제로 `jong(previous) + current-token`을 key로 만든다. 따라서 148이 문맥 부분주소의 첫 깨끗한 자연 LM 소유권 판이다.

### 정정 6 - GLIM116→120의 `-0.286 BPC`는 깊이 단독 효과가 아님

116은 6층이며 기존 `label_smoothing=0.1`을 썼고, 120은 12층과 `label_smoothing=0.0`을 함께 적용했다. 119의 50M 분리는 다음을 보였다.

| 조작 | 50M 이득 |
|---|---:|
| 6층에서 label smoothing 0.1→0 | +0.1010 BPC |
| ls0에서 6층→12층 | +0.0918 BPC |

따라서 둘 다 양성이나, 2G의 전체 `-0.286`을 깊이에 귀속하면 안 된다.

### 정정 7 - GLIM129는 Transformer 기울기 관측이지 attention 인과 증명이 아님

동일 계약에서 측정된 값은 유효하다.

| train | XL | Transformer | XL 우세 |
|---:|---:|---:|---:|
| 50M | 2.965800 | 3.158120 | 0.192320 |
| 100M | 2.808219 | 2.902751 | 0.094531 |
| 200M | 2.694756 | 2.721507 | 0.026751 |

3점 slope는 XL `-0.135522`, Transformer `-0.218307 BPC/doubling`이었다. 다만 단일시드, 공통 LR, 1 epoch, 서로 다른 입력/위치/output/FFN 구조다. 이 결과는 “이 레시피에서 Transformer가 더 빨리 따라왔다”까지다. “attention이 원인” 또는 “고정 상태가 원인”은 가설이다.

129의 RareBPC는 규모별 평가 토큰 수가 42→22→8로 바뀐다. 고정 시험지가 아니므로 희귀 스케일링 곡선으로 사용하지 않는다.

## 3. 재감사 뒤에도 살아 있는 법칙

### 3.1 GLIM의 고정 거리는 의미가 아니다

GLIM Hamming과 분포 의미거리의 설명력은 약 `R²=0.76%`였다. 단순 자모 공유가 더 높았고, random fixed feature가 GLIM 입력을 이긴 판도 있다. 따라서 비트 유사도, 공명, 정적 장, GF(2) 거리로 의미를 직접 읽는 계열은 닫힌다.

### 3.2 시간 좌표의 조건수는 실제 병목이었다

log-decay는 61의 3시드에서 `+0.0347/+0.0306/+0.0270 BPC`, 104의 450M에서 `+0.0377`을 냈다. 이는 수백 실험 중 재현성과 규모 지속성이 가장 깨끗한 양성이다.

### 3.3 문맥 관계의 표현 차수가 오를수록 좋아졌다

같은 50M 계열에서 RWKV `3.408969`보다 mLSTM `3.322930`이 `0.0860 BPC` 좋았고, 이득은 창 뒤쪽에서 더 컸다. 현재 근거가 허용하는 해석은 다음이다.

```text
RWKV: 채널별 시간 통계
mLSTM: query 가능한 고정 크기 행렬 관계 기억
Transformer: 토큰별 KV를 창 안에서 직접 보존
```

다만 mLSTM의 이득이 GLIM58과 특별히 상호작용했다는 대조는 아직 없다.

### 3.4 Muon은 몸이 아니라 학습 조건을 개선했다

봉인 XL H768×12에서 hybrid Muon은 50M `2.965800→2.901105`, 100M `2.808219→2.755355`로 개선했다. 절대값은 좋아졌지만 50→100 하락량은 AdamW XL보다 약간 작았다. “더 좋은 최적화 절편”이지 새 기억 기전이나 slope 해결은 아니다.

### 3.5 출력은 joint 경쟁을 보존해야 한다

독립 bit BCE와 완전 초중종 분해 출력은 큰 폭으로 실패했다. GLIM 구조는 joint softmax를 대체하지 않고 zero-init 잔차나 backoff로만 넣는 편이 안전했다.

### 3.6 exact memory는 generic sidecar다

관측 successor를 final log-probability에서 섞는 방식은 강했다. 그러나 full GLIM 주소 exact match는 token-ID exact match와 동형이다. true component가 matched shuffle을 이긴 몫만 GLIM 고유 효과다.

## 4. 실제로 비어 있던 칸

### 1순위 - 문맥 부분주소 backoff: GLIM148

`(jong(previous), current token)`으로 후속 분포를 backoff하는 판이다. token-ID exact memory와 세 개의 빈도대 일치 종성 shuffle을 함께 둔다. 634와 달리 candidate 출력 속성이 아니라 문맥 key를 바꾼다.

이 판이 통과해도 예상 범위는 작은 GLIM 소유권이다. 본체 엔진, slope, BPC 1.5 주장은 아니다. 50M PASS 뒤에는 동일 table을 4배 데이터로 키워 소유분이 유지되는지 봐야 한다.

### 2순위 - 승자 몸체의 입력 소유권 2×4

아직 가장 중요한 미확인이다.

| body | GLIM58 | matched random58 | jamo one-hot | learned/low-rank token code |
|---|---|---|---|---|
| RWKV | 필요 | 필요 | 필요 | 필요 |
| mLSTM+Muon | 필요 | 필요 | 필요 | 필요 |

이 interaction이 없으면 “GLIM+mLSTM”이 아니라 “mLSTM이 원래 좋았다”가 기본 결론이다. 이 판은 성능 대박 실험이 아니라 논문의 소유권 실험이다.

### 3순위 - 고정 상태를 넘는 계층 관계 기억

현재까지 local attention, HOLA cache, BREM, TTT-MLP는 T256 강한 본체에서 `+0.020`을 못 넘었다. 그러나 이들은 대체로 고정 슬롯을 옆에 붙이거나 짧은 창에서 시험했다. **문맥 길이에 따라 상태 용량 자체가 로그로 자라는 행렬 기억**은 시험하지 않았다.

가장 직접적인 후보는 `Hierarchical Relation Memory`다.

```text
level l stores a matrix summary for a span of about 2^l tokens
new events enter level 0
equal-scale spans merge by binary carry
query reads all active levels with independent nonnegative gates
state/read cost grows O(log T), not O(T)
```

개념식:

```text
C[l] <- merge(C[l], k v^T, importance)       when level l is active
o_t  = sum_l softplus(g_l(q_t)) * Read(q_t, C[l])
```

이 후보는 “mLSTM matrix를 하나 더 붙인다”가 아니라 기억 용량이 문맥과 함께 자란다는 점에서 다르다. 다만 GLIM129가 고정 상태를 원인으로 증명한 것은 아니므로, 먼저 MQAR/선택복사와 T4096에서 확인해야 한다. T256 1,000-step BPC만으로 죽이면 질문 자체가 무효다.

인접 1차 문헌도 같은 빈칸을 가리킨다.

- Palimpsa (2026): fixed-capacity gated linear memory의 interference를 metaplastic importance state로 줄임. https://arxiv.org/abs/2602.09075
- Adaptive Memory Decay for Log-Linear Attention (2026): Fenwick-tree hierarchy로 상태를 `O(log T)`로 늘리고 content-dependent level decay를 사용. https://arxiv.org/abs/2605.06946
- Gated Slot Attention (2024): compact recurrent state에서 context-aware read와 adaptive forgetting으로 recall을 개선. https://arxiv.org/abs/2409.07146
- xLSTM (2024): mLSTM의 matrix memory와 covariance update. https://arxiv.org/abs/2405.04517
- Zoology/MQAR (2023): 효율적 시퀀스 모델의 associative recall 결손을 분리 평가. https://arxiv.org/abs/2312.04927

### 4순위 - stateful T4096 xLSTM

현재 주력 xLSTM은 T256/T512 window 안에서 학습되고 창 사이 상태를 넘기지 않는다. T4096과 contiguous state passing은 실험순서 문서에도 PARK로 남았다. 이 축은 BPC slope보다 주제 유지, 사건 회상, 장기 복사를 보는 판이다.

## 5. 새 알고리즘의 가장 정직한 형태

이 재감사가 허용하는 GLIM용 일반식은 세 평면이다.

```text
e_t = Decoder(phi(x_t))

local_t = mLSTM_Muon(e_t, local_(t-1))

hier_t  = HierarchicalRelationMemory(
            query=local_t,
            write=(k_t, v_t),
            levels=log2(context)
          )

logit_t(y) = JointHead(local_t + hier_t, y)
           + optional_context_partial_address_residual(y)
```

- `Decoder(phi)`는 정보 복원이 아니라 학습 가능한 비선형 좌표 해석이다.
- 본체는 검증된 mLSTM+Muon을 유지한다.
- 계층 관계 기억은 문맥과 함께 용량이 늘어야 한다.
- GLIM partial-address residual은 148이 true-vs-shuffle을 이길 때만 붙인다.
- 출력은 joint softmax를 유지한다.

이름을 붙인다면 `GLIM-HRM` 정도가 맞다. 아직 결과가 없으므로 발명 완료나 대박이라고 부르지 않는다.

## 6. 앞으로의 판정 순서

1. GLIM148 완주: `D-B`, `D-E`가 모두 양수인지 확인.
2. 148 PASS 시 4× memory-data 지속성 확인. 반감하면 cache 보조기로 강등.
3. mLSTM+Muon 입력 2×4 소유권 판으로 GLIM 기여를 분리.
4. GLIM-HRM은 MQAR/선택복사/T4096에서 fixed mLSTM과 먼저 비교.
5. 장기 프로브 PASS 뒤에만 50M 자연 LM.
6. 50M 이득이 `+0.020` 이상이면 100/200M slope. 단, 모델별 LR/수렴을 따로 최적화하고 최소 3시드 확인.

## 7. 논문 주장 경계

현재 말할 수 있음:

- GLIM58은 충돌 없는 구조 코드이며 선형 입력 prior를 제공한다.
- 고정 Hamming geometry는 의미거리를 거의 설명하지 못한다.
- log-decay, mLSTM body, Muon optimizer는 각각 특정 계약에서 BPC를 개선했다.
- candidate-output 종성 구조에는 작지만 재현된 GLIM-owned 잔차가 있다.

현재 말할 수 없음:

- GLIM58이 정보 손실 코드다.
- rank 37이 약한 scaling slope의 확정 원인이다.
- 442M에서 실제로 Transformer가 역전했다.
- rare entropy가 낮아 rare prediction을 이겼다.
- mLSTM이 GLIM 구조를 특별히 읽었다.
- 116→120의 전체 개선이 깊이 효과다.
- Transformer slope 우세의 원인이 attention이다.
- 600개 자연 LM 실험이 모두 실패했다.
- 현재 후보가 BPC 1.5에 도달한다.

## 한 문장 결론

> Daybreak 재감사가 찾은 가장 큰 것은 새 양념이 아니라 잘못 잠근 문 하나다. GLIM58은 정보가 사라진 37차원 벡터가 아니라 비선형 해독 가능한 주소이며, 다음 본선은 비트거리를 더 섞는 일이 아니라 문맥과 함께 용량이 자라는 관계 기억에 그 주소의 부분구조를 검증된 잔차로 연결하는 일이다.

