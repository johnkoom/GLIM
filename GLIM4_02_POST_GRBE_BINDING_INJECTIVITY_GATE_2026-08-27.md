# GLIM4-02 post-GRBE binding-injectivity gate

## Verdict

`NO_ADMISSIBLE_GPU_EXPERIMENT__RELATION_CAPACITY_BOUND_EXPOSED`

GRBE의 실패는 단순한 최적화 실패가 아니다. 현재 상태가 내용은 남겨도
`어느 주소와 어느 내용이 한 쌍이었는가`를 보존하지 못한 것이 원인이다.

## 다음 몸통이 반드시 만족할 불변량

서로 다른 역할 `r1, r2`와 내용 `a != b`에 대해 상태 갱신 `S`는 최소한 다음을
동시에 만족해야 한다.

```text
S({r1:a, r2:b}) != S({r1:b, r2:a})             # pair-swap separation
S(pair blocks in any order) = same relation state # block-order invariance
Read(r1, S) = a and Read(r2, S) = b             # query decodability
Read(r, S + unrelated decoys) = Read(r, S)      # decoy stability
```

출력은 초·중·종을 따로 BCE로 맞춘 뒤 조합하면 안 된다. 합법 음절 전체의 공동확률을
직접 정규화해야 한다.

## 정보량 하한

고정된 `k`개 역할에 각각 `C`개 내용 중 하나를 독립적으로 결속하려면, 충돌 없는 상태는
최소 `C^k`개 필요하다. 즉 상태 정보량은 최소 `k log2(C)` bit다. 살아 있는 결속 수가
늘어나는데 상태 크기가 고정이면 정확한 결속을 무한히 보존하는 알고리즘은 존재할 수 없다.

따라서 가능한 길은 셋뿐이다.

1. 살아 있는 관계 수에 따라 실행 메모리가 늘어난다.
2. 고정 상태가 중요 관계만 학습해 손실 압축한다.
3. corpus 문맥을 외부 장부에 누적한다.

3은 GLIM4-01의 용량 폭증을 반복하므로 제외한다. RWKV는 2, xLSTM은 큰 행렬 상태로
2의 관계 용량을 늘린 사례다. Transformer KV는 1이다.

## 기존 실패가 이 불변량에서 보이는 이유

- Shared Operator Flow: 순서는 구별했지만 정확한 운반 주소가 없어 길이가 늘자 붕괴했다.
- PLSB: 고정 배치라 위치가 역할을 대신했다. pair-swap 불변량을 시험하지 않았다.
- GRBE: 내용 제거에는 민감했지만 marker 제거·교환에는 둔감했다. 결속이 아니라 내용
  주변분포를 저장했다.
- exact tape: 내용 운반은 해결하지만 주소-내용 결속과 질의 선택을 만들지 않는다.
- additive spike/vector state: 두 쌍을 한 익명 합으로 섞으면 pair-swap 충돌을 구조적으로
  막을 수 없다.

## 재탕 제거

다음 즉석 후보들은 불변량을 만족해도 새 후보로 열지 않는다.

- `key outer-product value`: mLSTM/fast-weight/associative matrix 재탕
- 입력-상태 multiplicative tensor: second-order RNN/KPS/TAPES 재탕
- XOR·순열 결속: VSA/XNOR 계열 재탕
- 역할별 고정 슬롯: 합성 정답 구조를 미리 배선한 것
- exact key/pointer/table: GLIM3/4 장부·pointer 재탕
- raw bit가 token embedding 뒤 사라지는 몸통: GLIM 소유 계산이 아님

## 허용할 다음 후보의 최소 계약

새 update/read algebra는 코드 작성 전에 아래를 수식으로 증명해야 한다.

1. pair-swap separation을 폭 증가 없이 보장한다.
2. pair block 순서와 decoy에는 불변이다.
3. 관계 용량이 파라미터 또는 살아 있는 실행 메모리와 명시적으로 증가한다.
4. raw GLIM `phase, bit`가 update와 read에서 끝까지 실행 신호로 남는다.
5. 위 재탕 목록의 변수 치환으로 환원되지 않는다.
6. 동일 용량 TRUE/SHUFFLE/TOKEN collision 시험을 등록한다.

이 여섯 항목을 만족하는 식이 아직 없다. 따라서 지금 GPU를 돌리면 새 발명이 아니라
이름만 바꾼 재시험이다. 다음 단계는 모델 구현이 아니라 이 algebra 한 개를 만드는 것이다.

## 근거

- `GLIM4_01_SHARED_OPERATOR_FLOW_SYNTHETIC_GATE.json`
- `GLIM4_01_SHARED_OPERATOR_CAUSAL_DECOMPOSITION_판정.md`
- `GLIM4_02_PLSB_SYNTHETIC_RESULT_2026-08-26.json`
- `GLIM4_02_GRBE_CONTENT_SELECTION_RESULT_2026-08-27.json`
- `GLIM4_02_GRBE_EXACT_CREDIT_CEILING_RESULT_2026-08-27.json`
- `GLIM4_02_THREE_BLOCK_BASE_HYPOTHESIS_REAUDIT_2026-08-27.md`
- `GLIM3_700_KPS_FUSED_CUDA_판정.md`
- `GLIM3_701_TAPES_판정.md`
