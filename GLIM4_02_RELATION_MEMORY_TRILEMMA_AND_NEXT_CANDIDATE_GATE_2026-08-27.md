# GLIM4-02 관계기억 삼중 딜레마와 다음 후보 관문

작성일: 2026-08-27  
판정: `NO_UNCONDITIONAL_DOMINANCE__DISTRIBUTIONAL_ASSUMPTION_REQUIRED`

## 삼중 딜레마

서로 독립인 `n`개 주소에 `r`가지 값을 쓰고 나중에 임의 주소를 정확히 묻는다면 최소
`n log2(r)` 상태비트가 필요하다. 따라서 관계기억은 셋 중 하나를 택해야 한다.

1. **고정 작은 상태**: 빠르고 작지만 서로 다른 과거가 충돌한다. RNN/RWKV/SSM 계열.
2. **가변 외부 상태**: exact recall은 좋지만 문맥과 함께 저장량이 큰다. attention/table/cache.
3. **구조 가정 압축**: 규칙·저랭크·stack·grammar가 맞으면 작지만 가정 밖 관계를 잃는다.

세 조건을 모든 sequence에서 동시에 이기는 알고리즘은 정보론적으로 없다. Transformer보다
품질·속도·메모리를 모두 이기려면 자연언어 분포가 가진 실제 압축가능성을 더 잘 잡거나,
동일 연산을 더 싼 하드웨어에서 실행해야 한다.

## 지금까지의 위치

- RWKV/xLSTM은 1번의 강한 근사다.
- Transformer는 2번으로 recall을 산다.
- GLIM4 장부, GAST, GTRS는 서로 다른 3번 가정을 시험했다.
- canonical glyph 구조를 semantic 구조로 둔 가정은 자연자료에서 반복 반증됐다.
- unseen-target 판도 입력되지 않은 lexical identity를 compiler가 만들 수 없음을 확인했다.

복호 가능한 GLIM 부호는 이 딜레마의 정보량을 바꾸지 않는다.

## 다음 후보의 필수 제출물

다음 후보는 이름이 아니라 아래를 먼저 적어야 한다.

1. 자연언어의 어떤 분포 가정을 이용하는가.
2. 그 가정이 틀릴 때 어떤 정보가 손실되는가.
3. 같은 상태비용의 RWKV/xLSTM과 같은 외부메모리의 attention보다 왜 유리한가.
4. GLIM compiler가 update/storage/sample/hardware 중 무엇을 실제로 줄이는가.
5. 합성 정답법칙이 아니라 train-only 자연자료에서 그 가정의 적용질량이 충분한가.

하나라도 없으면 코드를 열지 않는다.

## 바로 폐기되는 재탕

- surprise 사건만 저장: 중요도와 surprise가 같지 않고 Hybrid Associative Memory/cache 계열.
- covariance 추가: Kalman/RLS/Bayesian Layer 계열.
- learned compression state: TTT/Trellis/fast-weight 계열.
- bit resonance/XOR binding: VSA/HDC 계열.
- stack/graph/ledger 확대: 가변 외부상태 또는 프로그램 가정 계열.
- fixed glyph action 확대: 자연 소유권 반증 완료.

## 남은 실제 연구문

```text
자연 한국어에서 관계 대부분을 작은 recurrent state로 설명하고,
그 상태가 못 설명하는 소수 관계만 명시적으로 남길 수 있는가?
```

이 질문 자체는 generic하다. 새 후보를 열려면 `무엇을 남길지`가 target-free하게 예측되고,
그 선택이 기존 residual cache보다 다른 불변량을 가져야 한다. 아직 그 식은 없다.

## 문헌 경계

- Arora et al., Simple linear attention language models balance the recall-throughput tradeoff,
  ICML 2024.
- Brown, Bun, Smith, Strong Memory Lower Bounds for Learning Natural Models, COLT 2022.
- Li, Wang, Zhang, Multi-Pass Memory Lower Bounds for Learning Problems, COLT 2025.

