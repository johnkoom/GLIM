# GLIM4-02 지연 인과기억 승격 사전 환원 감사

작성일: 2026-08-27  
판정: `REJECT_BEFORE_CODE__FUTURE_GRADIENT_CACHE_SELECTION`

## 후보

현재 surprise가 큰 사건을 바로 저장하지 않고, 사건 `i`가 뒤의 여러 next-symbol 오차에
실제로 준 영향을 잠시 누적한 뒤에만 장기 관계메모리로 승격한다.

```text
z_(i,t) = partial h_t / partial event_i
I_i     = sum_(t=i+1..i+W) |gradient_h(loss_t)^T z_(i,t)|
promote i if I_i is among the bounded top-K
```

이는 `놀라움 = 중요도`라는 기존 실패를 피하고 실제 downstream credit를 쓰려는 안이다.

## 여섯 식 감사

- `State`: recurrent state + 길이 W probation buffer + K개 관계 cache.
- `Write`: 미래 영향 `I_i`가 큰 event를 cache에 쓴다.
- `Read`: 현재 learned query와 cache key의 유사도로 value를 읽는다.
- `Credit`: 위 future-gradient influence.
- `LegalOutput`: GLIM legal joint decoder로 가능하다.
- `Compose`: 정확 합성을 하려면 A구간 event의 eligibility가 B구간 loss에 미치는 Jacobian
  transfer를 보존해야 한다.

마지막 항목에서 새 문제가 생긴다. exact transfer는 전체 BPTT 기록이나 RTRL급 Jacobian
상태를 요구한다. 이를 짧은 trace로 자르면 단순 eligibility cache가 된다.

## 환원

1. `I_i`를 정확히 계산하면 미래 gradient 기반 token importance/attention attribution이다.
2. W 뒤에 top-K로 남기면 selective cache·learned eviction·episodic memory다.
3. 순간 prediction error로 근사하면 HAM/Titans/prediction-error consolidation 계열이다.
4. gradient step으로 memory를 쓰면 GradMem/TTT다.
5. eligibility를 저차원으로 자르면 e-prop/RTRL 근사이고 장거리 관계를 버리는 위치만 바뀐다.

따라서 이 후보는 무엇을 저장할지에 더 좋은 교사를 줄 수는 있지만, 새 관계상태나 새
read algebra가 아니다. exact판은 비싸고 causal delay가 있으며 근사판은 기존 cache 선택이다.

## GLIM 감사

event를 GLIM bit로 저장해도 의미 중요도 계산은 generic future loss에서 온다. GLIM58은
문자 ID보다 저장비트가 작지 않고, compiler는 `I_i` 계산이나 semantic query 비용을 줄이지
않는다. GLIM 소유 불변량도 없다.

## 결정

코드·GPU를 열지 않는다. delayed influence는 기존 cache의 진단/교사로는 쓸 수 있으나
현재 발명 목표의 새 뇌로 승격하지 않는다.

## 문헌 경계

- Learning what to remember, ALT 2022.
- Long-Range Language Modeling with Selective Cache, EMNLP Findings 2023.
- GradMem, ICLR 2026 TTU.
- Gated Differentiable Working Memory, arXiv:2601.12906.
- Hybrid Associative Memories, arXiv:2603.22325.

