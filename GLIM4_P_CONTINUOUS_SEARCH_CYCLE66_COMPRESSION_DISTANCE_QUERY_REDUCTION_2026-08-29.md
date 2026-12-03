# GLIM4-P 연속 이론탐색 66차 — 압축거리 전역질의 환원

작성일: 2026-08-29  
상태: `COMPRESSION_DISTANCE_QUERY_INHERITS_COMPRESSOR_STATE__NO_ESCAPE_FOUND`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_66
```

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM 비트를 지우지 않는 고유 일반 예측기관이 여섯 메커니즘,
  비동형 상태 불변량, matched TRUE/SHUFFLE/TOKEN을 갖춘다.

현재 병목:
  작은 Theta와 큰 sequence-local W(T)는 허용되지만, dense hidden 없이
  현재 문맥에 필요한 과거 항목을 고르는 global query가 없다.

이번 후보의 직접 주장:
  벡터 유사도 대신 두 GLIM bitstring의 공동 압축 절약량을 query로 사용한다.

직접 측정값:
  query-only next-choice NLL, nonlocal 적용질량, TRUE-control 증분,
  Theta/D/W(T), query당 압축횟수와 wall-time.

범위 이탈 방지:
  분류·검색 응용이 아니라 다음 GLIM choice 예측의 Read를 직접 감사한다.
```

## 문헌의 양성 원리

Cilibrasi와 Vitanyi의 NCD는 별도 feature vector 없이

```text
NCD_C(x,y)
  = [C(xy) - min(C(x),C(y))] / max(C(x),C(y))
```

로 두 객체의 공유 압축가능성을 재며, 여러 영역의 clustering에서 작동했다. 이상적인
normalized information distance는 Kolmogorov complexity를 쓰므로 universal하지만 계산
불가능하고, 실제 NCD는 선택한 compressor `C`의 근사다.

이는 다음 양성 원리를 준다.

```text
주소와 query를 dense embedding으로 평균하지 않고도,
두 raw bit 객체가 공유하는 재사용 법칙의 code-length로 관련성을 정의할 수 있다.
```

## 종이 후보 — GLIM conditional-compression query

문맥 안의 과거 episode `E_i`, 현재 causal prefix `Q_t`, successor `Y_i`에 대해

```text
gain_C(E_i,Q_t) = C(E_i) + C(Q_t) - C(E_i || Q_t)
```

가 큰 episode만 골라 successor의 합법 GLIM branch 질량을 집계한다.

```text
State:
  fixed compressor C + sequence-local raw GLIM episode ledger W(T).

Write(address,value):
  address = raw episode E_i, value = 그 뒤의 legal choice Y_i.

Compose(S_A,S_B):
  episode 경계를 보존한 ledger 결합과 C의 streaming state 합성.

Read(query,state):
  Q_t와 각 E_i의 conditional compression gain으로 선택·가중.

Credit:
  retrieved successor mixture의 prequential next-choice NLL.

LegalOutput:
  선택된 successor 질량을 GLIM-C legal branch 안에서만 정규화.
```

후보가 주장하는 비동형 불변량은 literal suffix equality나 dense dot product가 아니라
`joint description-length synergy`다.

## 코드 전 환원

그러나 실제 query는 `gain_C` 식이 아니라 **compressor C가 발견할 수 있는 반복**이 결정한다.

| C의 실제 내부 | query가 보는 것 | 기존 환원 |
|---|---|---|
| LZ/PPM/CTW/dictionary | 동일 substring·suffix·frequency | exact ledger/context tree |
| grammar/MDL compressor | 공유 phrase·production | grammar/program induction |
| Boolean/logic compressor | 미리 정한 predicate·clause | CBPD/Tsetlin/Boolean law |
| neural compressor | hidden predictive state | vector/RNN/Transformer가 의미기관 |
| GLIM-C legal compressor만 | 초중종·phase·forced branch | local code prior, 비국소 의미 없음 |

즉 NCD는 새 관계를 발견하는 연산이 아니라 `C`가 이미 소유한 관계를 scalar 거리로 다시
읽는다. `C`가 막힌 address/query birth를 해결하지 않으면 NCD도 해결하지 못한다.

## 직접 반례와 공학

1. 의미상 같은 두 문맥이라도 `C`가 공유 program을 찾지 못하면 gain은 0이다.
2. 이상적인 Kolmogorov query는 계산 불가능하므로 실행 가능한 후보가 아니다.
3. ledger 항목이 `N`개면 naive query는 episode pair 압축을 `O(N)`회 수행한다. 모든 시점의
   총비용은 최소 `O(T^2)`이며, index를 붙이면 그 index의 feature가 다시 실제 query가 된다.
4. 2024 Neural NCD 연구에서도 압축률 우위만으로 text classification 정확도를 예측하지
   못했다. 따라서 좋은 next-bit compressor가 자동으로 좋은 semantic selector가 된다는
   확대는 금지한다.
5. full-character equality에서 생긴 압축 절약은 일대일 TOKEN 재부호화에도 존재한다.
   TRUE 고유분은 canonical partial program의 공동 절약에서만 나와야 하지만, 기존 자연
   relation-law 증분은 등록문턱보다 두 자릿수 작았다.

## 여섯 메커니즘 판정

| 항목 | 형식상 가능 | 남은 실패 |
|---|---|---|
| State | raw ledger와 compressor state | predictive abstraction은 C가 소유 |
| Write | episode/successor 분리 | episode boundary·address birth 미해결 |
| Compose | concat 가능 | 실용 compressor state가 exact associative하지 않을 수 있음 |
| Read | compression gain 순위 | 의미선택 능력을 C에서 빌림 |
| Credit | mixture NLL | C 자체까지 고치면 기존 model training으로 환원 |
| LegalOutput | GLIM-C로 가능 | query 고유성 증거 없음 |

## 판정

```text
판정: NO_NEW_HYPOTHESIS_FOR_COMPRESSION_DISTANCE_QUERY
```

압축거리 자체는 비벡터 similarity라는 양성 증거지만, GLIM-P의 빠진 query generator는 아니다.
LZ/CTW/grammar/Boolean/neural compressor 중 무엇을 넣느냐가 결과를 전부 결정하며 모두 기존
실패 또는 금지 계열로 환원된다. 코드·학습·GPU는 열지 않는다.

다음 후보가 통과하려면 distance 공식을 제시하는 것으로 부족하다. **downstream reranker 없이**
query 자체가 exact suffix보다 next-choice NLL을 낮추고, 그 증분이 TRUE에서 SHUFFLE/TOKEN보다
각각 `>=0.03 BPC`, nonlocal 적용질량 `>=5%`가 되는 구조적 이유를 먼저 내야 한다.

## 외부 근거

- https://arxiv.org/abs/cs/0312044
- https://arxiv.org/abs/2410.15280

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE40_ADDRESS_BIRTH_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE45_VERSION_SPACE_COMPRESSION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE61_INCREMENTAL_BINDING_SIGNAL_CENSUS_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE64_PARAMETER_LEDGER_COST_SEPARATION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE65_CONDITIONAL_MEMORY_SUCCESS_CAUSE_REDUCTION_2026-08-29.md`

