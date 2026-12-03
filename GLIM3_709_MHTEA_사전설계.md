# GLIM3-709 MHTEA 사전설계

이름: **Multi-Horizon Temporal Event Address**.

708은 글자에 영구 부여한 학습 product 주소가 같은 68칸의 flat 주소보다
`-0.10182 BPC` 나빴다. 709에서는 글자가 아니라 **지금의 문맥 사건**에만 주소가
생기고 다음 시점에 사라진다.

## 계산 원리

train-only induction 6M에서 빈번한 직전 4글자 문맥 8,192개를 고정한다. 각 문맥이
1·2·4칸 뒤에 무엇을 부르는지 세 개의 독립 sparse 미래서명을 만들고, 각 지평을
256개 hard 상태로 결정론적으로 묶는다.

```text
event_address(context_t) = (state_next1, state_next2, state_next4)
```

fit 4M에서 세 상태장부가 다음글자를 세고, exact bigram을 공통 Bayesian prior로 사용한
뒤 세 확률의 geometric product를 정규화한다. full address는 세 시간지평의 교집합이고
각 부분주소는 다른 문맥 사건들과 미래관계를 공유한다. validation에서는 주소표와
장부를 고치지 않는다.

## 팔과 동일예산

- `MHTEA`: 3x256개의 학습된 시간지평 부분상태.
- `SHUFFLE`: 같은 tuple multiset을 문맥빈도 8분위 안에서 이동.
- `TOKEN`: 같은 256^3 공간의 무작위 tuple.
- `FLAT768`: 같은 세 미래서명을 768개 단일상태로 묶은 비조립 대조.
- `EXACT_BIGRAM`: 모든 팔의 공통 fallback/prior.
- `EXACT_TOP_CONTEXT`: 8,192개 문맥마다 독립 장부를 둔 비현실적 용량 상한.

MHTEA/SHUFFLE/TOKEN/FLAT768은 모두 768개 `row x vocab` count budget이다. 문맥 lookup,
fit schedule, smoothing, fallback도 같다. 618과 달리 random projection이 없고 상태 수가
정확히 고정되며, 출력 GLIM code tree가 아니라 동적 사건주소 자체가 다음글자 확률을
계산한다.

## 구현문

```text
EXACT_BIGRAM - MHTEA >= 0.15 full-character BPC
min(SHUFFLE,TOKEN,FLAT768) - MHTEA >= 0.10 BPC
MHTEA - EXACT_TOP_CONTEXT <= 0.15 BPC
validation top-context coverage >= 0.25
각 축 256상태 전부 사용, full tuple unique rate >= 0.95
finite, normalization, split/provenance, row-budget, tuple-multiset audit PASS
SHUFFLE tuple moved rate >= 0.95
```

실패하면 top-context 수, 상태 수, 지평, smoothing, 결합온도를 조정하지 않고 동적
다중시간 clustering 계열을 닫는다. 통과할 때만 주소 birth/death를 온라인 causal
register로 바꾼 GPU 몸통을 만든다. 외부 pretrained model·weight·embedding·teacher는
사용하지 않는다.
