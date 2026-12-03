# GLIM4-01 DHBA 이후 비단조 고정상태 삼분법 감사

작성일: 2026-08-26  
상태: `THEORY_REVIEW__NO_NEXT_EXPERIMENT_AUTHORIZED`

## 출발 사실

DHBA component-pair 판은 canonical 소유권을 크게 보였지만 장기 union을 제거한 대조가
`0.065974 BPC` 더 좋았고, order64보다 `3.331580 BPC` 나빴다. 즉 다음 후보는 단순한
forget gate가 아니라 **순서를 보존하면서 틀린 과거를 제거하는 상태**여야 한다.

사후 원인분해에서 같은 split full-character bigram은 `5.209780 BPC`로 order64
`5.338653`보다도 좋았다. DHBA TRUE `8.670233`의 큰 구멍은 장거리 이전에 phase별
독립 출력이 현재글자→다음글자 joint를 버린 탓이다. 다음 후보는 비단조 상태뿐 아니라
exact prefix-conditioned 초·중·종 joint를 동시에 가져야 한다.

## 고정상태 삼분법

입력까지 다시 읽지 않는 streaming 모델을

```text
s_(t+1) = F(s_t, phase_t, bit_t)
P(next bit) = G(s_t, parser_t)
```

라 하자. `s_t`가 유한 크기면 임의 길이 history는 반드시 같은 상태로 합쳐진다. 합친 뒤
필요한 과거를 다시 구별하는 방법은 세 종류뿐이다.

1. 사건을 주소와 함께 남긴다: table, window, stack, cache, pointer, KV.
2. 과거를 가중 예측통계로 압축한다: WFA/OOM/PSR/RNN/SSM/reservoir.
3. 미리 정한 유한 symbolic path만 보존한다: DFA/NFA/context automaton.

1은 현재 계약에서 제외된다. 2의 linear WFA와 linear second-order RNN은 표현적으로
동일하고, GLIM의 가역 재부호화는 exact Hankel rank를 낮추지 않는다. sparse 또는 binary로
써도 예측통계라는 종류는 바뀌지 않는다. 3은 허용되지만 자연언어 순서를 충분히 담으려면
학습 context graph가 커져 장부가 되거나, 작은 grammar만 남겨 의미문맥을 잃는다.

## 검토한 비단조 후보

### component move-to-front 순열

68개 component의 마지막 출현순위를 permutation으로 유지하면 상태는 고정이고 포화되지
않는다. 그러나 이는 last-occurrence/LRU의 정확한 재부호화다. 다음 글자와 연결하려면
`permutation -> output` table 또는 weighted readout이 다시 필요하고, component 순위 자체는
순서 있는 실제 글자열을 복원하지 못한다. 기존 recency router 계보와 겹치므로 실험 전 기각.

### mismatch-pruned antichain NFA

미래 bit가 맞지 않는 path를 지우는 것은 DHBA 원안에 가장 충실하다. 그러나 learned path
목록이 corpus suffix라면 Aho-Corasick/variable-order context graph이며 장부의 graph encoding이다.
작은 고정 path family만 쓰면 order64와의 `3.33 BPC` 구멍을 메울 하한이 없다. 현재는 기각.

### sparse weighted hypothesis filter

가설마다 정수 log-weight를 두고 정상화·경쟁시키면 monotone 포화는 해결된다. 하지만 이는
sparse WFA/HMM이고, active weight vector가 바로 learned predictive state다. 기존 OOM/PSR,
350Q Hankel, KPS/recurrent 계보의 새 표기이며 TRUE에만 낮은 rank가 있다는 증거가 없다.
현재는 기각.

### order64 Boolean 회로합성

order64 key->count 함수를 BDD/Boolean circuit로 압축하면 품질을 보존할 가능성은 있다.
그러나 corpus suffix 장부를 회로로 distill하는 것이고, 기존 clause/forest/predictive-logic
계보의 압축판이다. 회로크기 분리 하한이 없으므로 실험 전 기각.

## 객관적 결론

비단조라는 말만 추가해서는 새 알고리즘이 되지 않는다. 현재 조건을 모두 유지한 채
order64 품질, `+0.10` GLIM 소유권, 작은 고정상태를 동시에 보장하는 후보는 아직 없다.
지금 새 코드를 열면 구조발명이 아니라 MTF·WFA·context trie·logic distillation 중 하나의
번호판 교체다.

다음 실험을 열려면 최소 하나의 **새 정보원**이 먼저 증명돼야 한다.

- TRUE canonical component가 TOKEN/SHUFFLE보다 더 작은 predictive rank를 갖는 자연 자료 증거
- 같은 BPC에서 order64 suffix graph를 100배 이상 줄이는 GLIM phase 회로복잡도 분리
- 기존 OOV 사건보다 훨씬 큰 적용질량을 가진 exact component composition 사건
- 특정 bit 하드웨어에서 같은 품질 모델에 재투자 가능한 100배급 연산 이득

이 중 하나도 없이 다음 실험을 여는 것은 금지한다.

## 문헌 경계

- WFA/OOM/PSR 통합: <https://jmlr.org/papers/v16/thon15a.html>
- single-trajectory spectral WFA: <https://proceedings.mlr.press/v70/balle17a.html>
- WFA와 linear 2-RNN의 표현 동치: <https://proceedings.mlr.press/v89/rabusseau19a.html>
- language-model WFA 근사최소화: <https://proceedings.mlr.press/v153/lacroce21a.html>

일반 WFA·NFA·MTF·BDD를 GLIM 이름으로 바꾸는 것은 발명 주장에 포함하지 않는다.
