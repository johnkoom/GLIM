# GLIM4-P 연속 이론탐색 57차 — 2026 binding 메커니즘 3종 환원

작성일: 2026-08-29  
상태: `THREE_NEW_MECHANISMS_REDUCED__NO_NONLEDGER_GLIM_BINDING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_57
```

## 활성 GOAL 카드

- 현재 병목: raw GLIM에서 address-value 결합과 inverse query를 함께 학습하는 비장부 상태.
- 직접 측정값: 비국소 incremental TRUE gain이 SHUFFLE/TOKEN보다 각각 `>=0.03 BPC`.
- 범위: 일반 next-symbol predictive state만 본다. 시각·공간·외부 memory 응용으로 우회하지 않는다.

## 후보 A — Keyless Attention

### 새 점

표준 attention의 key cache를 없애고 value-space에서 routing한다. single-head와 square full-rank
value projection에서는 query projection을 재매개변수화해 표준 QK attention과 동치이며,
실측 KV cache를 50% 줄였다고 보고했다.

### 여섯 메커니즘

- `State`: 과거 token마다 value vector를 저장한 context-growing cache.
- `Write`: value append.
- `Compose`: cache concatenation.
- `Read`: 변환된 query와 value의 유사도로 선택.
- `Credit`: next-token gradient.
- `LegalOutput`: GLIM-C를 별도로 붙여야 함.

### 환원

key 정보가 사라진 것이 아니라 invertible value projection 안에 보존되어 query가 같은 bilinear
form을 계산한다. 과거 value row는 계속 문맥 길이만큼 자란다. 따라서

```text
keyless attention = reparameterized attention + value-only ledger
```

이며 GLIM literal이나 비장부 상태가 아니다.

## 후보 B — Phase-Associative Memory

### 새 점

복소 key/value를 outer product로 matrix state에 누적하고 conjugate query로 읽는다. 약 100M
WikiText-103에서 matched Transformer PPL `27.1`에 대해 `30.0`을 보고했다.

### 여섯 메커니즘

- `State`: complex matrix `S_t`.
- `Write`: `S += k v*` outer product.
- `Compose`: matrix accumulation/decay.
- `Read`: conjugate inner product query.
- `Credit`: next-token BPTT.
- `LegalOutput`: 별도 decoder.

### 환원

이는 위상 표현을 쓴 matrix fast-weight이며 mLSTM의 `key-value outer product + query read`와
상태대수가 같다. 논문 자체도 vector superposition의 간섭을 matrix로 옮겨 해결한다. GLIM bit는
complex vector로 투영되고, Transformer도 이기지 못했다.

## 후보 C — compositional hippocampal state spaces

### 새 점

벽·보상·landmark 같은 재사용 primitive의 state space를 조립하고 replay로 새로운 공간관계를
통합하면 새 환경에 일반화되는 결과가 보고됐다.

### 여섯 메커니즘

- `State`: primitive map과 landmark relation으로 구성된 spatial state space.
- `Write`: replay가 새 landmark-relative field를 추가/강화.
- `Compose`: 이미 주어진 spatial primitive map의 조립.
- `Read`: 현재 위치/목표에서 policy 조회.
- `Credit`: RL/replay update.
- `LegalOutput`: 언어용 메커니즘 없음.

### 환원

성공의 address와 relation type은 공간 좌표, 벽, landmark로 외부에서 주어진다. raw text에서
predicate·entity·query를 발견한 결과가 아니다. GLIM에 옮기면

```text
given primitive map -> compositional relation graph
```

가 되어 GTRS/explicit-address/graph ledger 계열로 돌아간다.

## 교집합 판정

| 후보 | binding | self-born address | 비장부 | direct GLIM | 판정 |
|---|---|---|---|---|---|
| Keyless | 있음 | learned vector | 아니오 | 아니오 | attention 재매개변수화 |
| PAM | 있음 | complex key | 고정 matrix이나 vector | 아니오 | mLSTM/fast-weight |
| hippocampal composition | 있음 | 외부 공간 primitive | graph/map 필요 | 아니오 | explicit relation map |

새 문헌은 `binding 자체가 불가능`하다는 말은 반박하지만, 성공할 때마다 **value rows, matrix
capacity, 외부 primitive map** 중 하나를 지불한다. 10차 기억하한을 깨는 네 번째 경우는 없다.

## 보존할 새 원리

Keyless Attention의 증명은 다음 경계를 더 정확히 만든다.

> address와 value를 두 배열에 따로 저장할 필요는 없지만, value가 address를 복원할 만큼
> injective해야 한다. 메모리 bit 자체는 없어지지 않는다.

따라서 다음 후보에서 `key를 없앴다`는 말만으로 비장부를 주장하지 못한다. 독립 address-value
map의 구별정보가 어느 물리상태에 남는지 반드시 센다.

## 판정

`NO_NEW_HYPOTHESIS` — 이 세 후보의 코드·학습·GPU만 닫는다. 활성 이론탐색은 계속한다.

## 문헌

- `Keyless Attention: Value-Space Routing and Value-Only Caching for Efficient Transformers`, 2026:
  https://arxiv.org/abs/2606.21848
- `Phase-Associative Memory: Sequence Modeling in Complex Hilbert Space`, 2026:
  https://arxiv.org/abs/2604.05030
- `Constructing future behavior in the hippocampal formation through composition and replay`, 2025:
  https://doi.org/10.1038/s41593-025-01908-3

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE3_TRIADIC_MEMORY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE12_MEMORY_REPRESENTATION_TRICHOTOMY_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE39_EXPLICIT_ADDRESS_SUCCESS_CAUSE_AUDIT_2026-08-29.md`
