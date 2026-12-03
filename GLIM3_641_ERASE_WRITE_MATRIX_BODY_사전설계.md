# GLIM3 641 — Erase/Write Matrix Body 사전설계

## 질문

기존 GLIM의 약점은 고정 폭 벡터 상태가 문맥을 덮어쓰는 방식에 있다. 별도
key축 erase와 value축 write를 갖는 행렬 상태를 처음부터 언어몸통으로 학습하면,
동일 GLIM58 입력과 동일 파라미터의 Transformer보다 작은 데이터에서도 더 빨리
학습하는가.

## 몸통

각 층·head의 상태는 `S_t in R^(d_k x d_v)`다.

```text
S_t = (I - k_t (b_t * k_t)^T) D_t S_(t-1)
      + k_t (w_t * v_t)^T
o_t = q_t^T S_t
```

`b_t`는 key축 erase, `w_t`는 value축 write, `D_t`는 channel decay다. 셋은
독립이다. 공개 Gated DeltaNet-2 논문의 recurrence에서 출발하지만 외부 코드,
weight, embedding, teacher는 가져오지 않고 로컬 PyTorch로 독립 구현한다.

## 1차 사망판

- 입력: 두 팔 모두 같은 raw GLIM58 learned projection.
- B: H256, 4층 erase/write matrix body.
- C: H256, 4층 causal Transformer, FF 폭을 조절해 파라미터 매칭.
- T256, 같은 5M prefix, 같은 window order, AdamW, effective batch 8.
- 1,000 step 전에 2-step smoke와 50-step throughput probe.
- B가 C보다 `0.03 BPC` 이상 좋고 finite/속도/VRAM 계약을 통과할 때만 50M 폭 확장.

이 판은 범용 scaling body를 묻는다. 통과 뒤에만 GLIM C/J/T hard-route와 matched
shuffle을 추가한다. body 효과와 GLIM 소유권을 한 판에서 섞지 않는다.
