# GLIM4-P 연속 이론탐색 45차 — version-space 증거압축 환원

작성일: 2026-08-29  
상태: `LOW_DIMENSION_LAW_ASSUMPTION_UNSUPPORTED__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_45
```

## 활성 GOAL 카드

```text
미해결 병목:
  raw GLIM에서 자생한 address/query로 비국소 관계를 선택 보존하는 비장부 상태가 없다.

후보의 직접 메커니즘:
  과거 표본 전체 대신, 가능한 GLIM-native 예측법을 구별하는 최소 반례 집합과
  그 반례가 만든 version-space 분할만 상태로 남긴다.

직접 측정값:
  상태 증가율, 자연자료 mistake/log-loss, TRUE-SHUFFLE/TOKEN 차이,
  relation 적용질량, 동일 품질 wall-time/memory.

우회 여부:
  응용·robustness가 아니라 일반 다음 GLIM 선택 예측의 상태 병목을 직접 다룬다.
```

## 성공 원리에서 나온 후보

- 증거 보존: 예측법을 실제로 구별한 관측만 남긴다.
- 주소/내용 분리: `address`는 예측법들이 갈라지는 canonical GLIM 조건이고,
  `value`는 관측된 합법 다음 branch다.
- 선택 읽기: 현재 GLIM prefix가 갈라놓는 생존 법칙만 읽는다.
- GLIM 형식: 합법 음절 전체의 공동분포와 compiler 불변량을 유지한다.

## 6개 기구

```text
State:
  GLIM-native Boolean transducer 법칙군 H의 version space V와 V를 복원하는 압축 반례 C.

Write(address, value):
  address = 현재 canonical GLIM prefix에서 V가 예측을 달리하는 분기 조건,
  value = 실제 합법 다음 branch.
  V <- {h in V : h(address)=value}; C는 같은 V를 재구성하는 최소 witness만 유지.

Compose(S_A, S_B):
  두 constraint 집합의 교집합을 취하고 같은 reconstruction 규칙으로 재압축.

Read(query, state):
  현재 prefix query에서 V의 SOA 또는 weighted majority가 합법 branch 확률을 냄.

Credit:
  실제 다음 branch가 틀린 법칙을 제거하거나 agnostic weight를 갱신.

LegalOutput:
  GLIM-C의 prefix-free choice grammar 안에서만 확률을 공동 정규화.
```

## 비동형성

후보의 불변량은 raw history, 최근 event cache, 고정크기 recurrent vector가 아니라
`아직 구별되지 않은 predictive laws의 disagreement topology`다. 개념군의 Littlestone
dimension이 유한하고 realizable이면 mistake 수와 압축 witness 수가 이력 길이 대신 그
dimension에 묶일 수 있다.

문헌 근거:

- Littlestone dimension은 realizable online learning의 최적 mistake bound를 규정한다.
  https://proceedings.mlr.press/v247/kozachinskiy24a/kozachinskiy24a.pdf
- Littlestone dimension과 extended compression scheme의 강한 연결이 증명됐다.
  https://arxiv.org/abs/2310.04812
- agnostic 경우의 최적 regret도 결국 최선 가설의 mistake `k`와 class dimension에
  의존한다. https://doi.org/10.1137/23M159915X

## 코드 전 반례

1. 자연언어 다음 선택은 하나의 작은 realizable Boolean law class가 아니다.
2. noise를 허용하면 exact version-space elimination은 깨지고, weighted expert 상태가
   가설 수만큼 필요해진다.
3. 작은 compression witness의 존재는 그 witness를 효율적으로 찾고 예측하는 계산법을
   보장하지 않는다. effective Littlestone dimension 2조차 computable online learner를
   충분히 보장하지 않는 반례가 있다. https://arxiv.org/abs/2411.15109
4. `H`가 유한 자동자이면 기존 predictive quotient이고, 문맥별 예외법을 포함하면
   program/grammar ledger이며, 큰 circuit ensemble이면 Boolean expert ecology다.
5. canonical GLIM이 TOKEN/SHUFFLE보다 `H`의 dimension 또는 witness 수를 크게 줄인다는
   자연자료 근거가 없다.
6. 기존 relation-law 감사에서 canonical 고유분은 `+0.002122 choice-BPC`, relation 이득의
   `7.94%`뿐이었다. 필요한 큰 저차원 법칙질량과 맞지 않는다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  canonical GLIM branch와 legal execution을 address/query domain으로 직접 사용한다.

형식 계약:
  constraint 교집합은 결합적이지만, 재압축 결과가 같은 V를 정확히 복원해야만
  S(A ++ B)=Compose(S(A),S(B))가 성립한다.

공학 경로:
  작은 law dimension이면 history 대신 witness만 저장할 수 있다.
  그러나 자연언어에서 작은 dimension과 효율적 reconstruction이 모두 미확인이다.

generic 부분:
  version-space, SOA, expert weighting, sample compression.

GLIM 고유분:
  legal branch domain과 compiler 조립뿐이다. predictor complexity 감소는 미확인이다.
```

## 판정

`BLOCKED_NO_NATURAL_LOW_DIMENSION_EVIDENCE`.

이 후보는 raw 장부와 형식적으로 다르지만 성공하려면 먼저 정한 작은 예측법군이 자연언어를
realizable 또는 낮은-regret로 덮어야 한다. 현재 자연자료는 오히려 canonical 재사용 법칙질량이
작다고 판정했다. 그러므로 코드·학습·GPU를 열지 않는다.

남기는 새 필요조건:

```text
history-independent state bound만으로는 부족하다.
그 bound를 만드는 natural law class가 train-only 자연자료에서 큰 적용질량을 보여야 하고,
class의 예측·압축·합성이 계산 가능해야 한다.
```

