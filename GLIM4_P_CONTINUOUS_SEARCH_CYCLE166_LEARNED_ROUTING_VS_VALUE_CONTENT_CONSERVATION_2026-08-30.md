# GLIM4-P 연속탐색 Cycle 166 — learned routing과 value content 보존의 분리

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__LEARNED_INDEX_COMPRESSES_ROUTING_NOT_RELATION_CONTENT`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE
```

## 사용자 지시·활성 GOAL 잠금

```text
목표:
  GLIM 문자-비트와 합법 실행·조립이 일반 embedding 전처리로 소실되지 않은 채
  동적 의미·문맥 관계를 학습·보존·선택 읽기하는 고유 predictor를 찾는다.

반드시 지킬 것:
  State/Write/Compose/Read/Credit/LegalOutput과 matched TRUE/SHUFFLE/TOKEN을 모두 요구한다.

하면 안 되는 것:
  Cycle87/91/92의 succinct retrieval·keyless ledger·exact membership 하한을 재실험하거나,
  index 크기 절감을 relation-value 기억 절감으로 승격하지 않는다.

이번에 허가된 범위:
  이론·문헌 감사만 한다. 코드, CPU 실험, 학습, GPU는 열지 않는다.
```

현재 병목은 Cycle165가 남긴 `self-grounded witness-free retrieval`이다. 이번 질문은 learned index가
자연 key 분포의 작은 법칙을 학습해 external witness·value ledger 없이 미지 relation value까지 복원하는지다.

## 기존 Cycle과의 중복 경계

- Cycle87: known-key static retrieval은 key 저장을 거의 없애도 relation value `nr` bit와 rebuild를 남긴다.
- Cycle91: 100M LCC는 모든 64-bit key를 제거해도 count value와 short table만 173.64MB이며 T64의 4.15배다.
- Cycle92: exact nonmember 판별은 `log2 binomial(|U|,n)` bit가 필요하고, MPHF는 known member의 위치만 준다.
- Cycle165: compact commitment는 supplied witness를 검증하지만 `(digest,key)->unknown value`를 수행하지 않는다.

따라서 Bloomier, Ribbon, MPHF, filter를 다시 제안하는 것은 중복이다. learned index가 새로울 수 있는 지점은
key 집합의 **분포 법칙을 학습해 위치 routing을 압축한다**는 점뿐이다.

## learned index의 실제 양성 원리

Kraska et al.의 learned index는 B-tree를 `key -> sorted record array의 position`을 근사하는 모델로 본다.
모델은 lookup key의 정렬순서·CDF 구조를 학습하고, 예측한 위치 주변을 search한다.

출처: https://arxiv.org/abs/1712.01208

ALEX는 이 원리를 update 가능한 workload로 확장하지만, model이 key 위치를 예측하고 gapped data node가
record를 저장한다. 삽입·삭제·분포 이동에는 data structure 수정과 model retraining이 필요하다.

출처: https://arxiv.org/abs/1905.08898

LearnedKV도 learned model이 full value를 생성하지 않는다. recent writes는 LSM에, 정렬된 complete
key-value pair는 Static Value Log에 저장하고 learned index가 그 위치를 가리킨다.

출처: https://arxiv.org/abs/2406.18892

즉 확인된 성공 원인은 다음이다.

```text
key distribution regularity
  -> approximate rank/location model
  -> 작은 routing metadata와 더 좁은 local search
  -> 빠른 record access
```

이것은 좋은 공학적 index 원리지만 record content를 없애는 생성법칙은 아니다.

## routing-content 보존 보조정리

서로 다른 key `K=(k_1,...,k_n)`와 value `Y=(y_1,...,y_n)`, `y_i in V`를 생각한다. learned router가

```text
r_theta(k_i) -> approximate location i
```

를 내고 별도 array `A[i]=(k_i,y_i)`를 읽으면, `theta`가 줄이는 것은 explicit pointer/tree metadata다.
같은 `K`를 고정한 채 `Y`에는 `|V|^n`개의 독립 할당이 가능하다.

1. `theta`가 key distribution만 보고 학습되면 모든 value 할당에서 동일하므로 `A` 없이 value를 구별하지 못한다.
2. `theta`가 value까지 보고 모든 query의 exact value를 복원한다면 서로 다른 value 할당은 서로 다른 state를
   가져야 하므로 `|theta| >= n log2|V|` bit다.
3. value array, exception table, local search window 또는 query witness를 남기면 그 정보가 external ledger다.

따라서 exact retrieval의 총계는

```text
total bits = routing model + keys/membership + values + exceptions + query side information
```

이며 routing model의 압축률만으로 total relation memory를 줄였다고 말할 수 없다. Zoology의 associative
recall 분석도 binary key-value recall을 one-way INDEX problem으로 환원해 RetNet이 해당 범위에서
`Omega(N)` bit를 요구함을 보인다. 이는 arbitrary content가 fixed streaming state에서 사라지지 않는다는
별도 확인이다.

출처: https://arxiv.org/abs/2312.04927

이 정리는 자연언어 value가 공유법칙을 가진 경우까지 부정하지 않는다. 다만 그때 압축을 만드는 주체는
learned **index**가 아니라 `(key/query)->predictive value`를 생성하는 shared content law다.

## 성공 원리 기반 후보 감사

```text
관측된 성공:
  learned index는 regular key CDF에서 작은 모델로 위치를 잘 예측한다.

지지된 원인:
  record content가 아니라 key order/rank의 낮은 복잡도다.

아직 없는 능력:
  raw GLIM proper-part에서 생긴 relation address가 content와 분리돼 저장되고,
  현재 query만으로 unknown predictive value가 선택 복원되는 능력.

검토한 메커니즘:
  GLIM bit relation key의 learned rank router + compact record array.

고유 예측:
  router만으로 value array·exception MDL까지 줄어야 GLIM-P 후보가 된다.

반증:
  value array/Value Log가 그대로 남거나 model이 key 위치만 예측하면 즉시 닫힌다.
```

반증이 원문 설계 자체에서 성립한다. 따라서 종이 후보로도 승격하지 않는다.

## 실패사 환원

| 새 이름 | 실제 상태 불변량 | 가까운 과거 계열 | 판정 |
|---|---|---|---|
| GLIM learned index | key-to-position 근사 + record array | Cycle87/92 | storage routing compiler |
| dynamic learned memory | model + gapped record nodes/retraining | Cycle35/46/75 | growing ledger |
| learned Value Log | LSM/index + full key-value log | F6/F7, Cycle91 | value 장부 보존 |
| value-generating index | model이 모든 value assignment를 구별 | Cycle58/165 | content 정보하한 |
| approximate semantic value | lossy value predictor | 새 메커니즘 없음 | BPC 관문 전 단계 |

## 여섯 메커니즘·근본·형식·공학 판정

```text
State:
  key distribution/rank model + 외부 record store다. relation content state가 아니다.

Write(address,value):
  address 위치를 갱신하고 value는 data node/log에 쓴다. 분리 저장은 되지만 장부가 남는다.

Compose:
  sorted runs나 nodes의 물리 merge/rebuild는 가능하다. 두 chunk의 relation content를 bounded state로
  합성하는 법칙은 아니다.

Read(query,state):
  query의 예상 위치를 낸 뒤 record store를 읽는다. store 없이 unknown value를 생성하지 못한다.

Credit:
  key-position error/CDF fit을 학습한다. next-loss가 relation carrier와 predictive value를 공동식별하지 않는다.

LegalOutput:
  한 record를 찾는 interface다. GLIM 합법 음절 전체의 정규화 공동분포가 없다.

근본 구조:
  GLIM proper-part는 generic key feature로만 쓰여도 동일하다. legal execution의 인과 소유권이 없다.

형식:
  routing과 content를 분리하면 exact value 정보하한이 명시적으로 남는다.

공학:
  CPU cache/I/O lookup에는 유용할 수 있으나 predictor가 생긴 뒤의 backend 최적화다.
  GPU 병렬 예측 우위나 relation-state 절감 근거는 아니다.
```

## 판정과 다음 비동형 조건

```text
맞음:
  learned index는 자연 key 분포의 regularity를 이용해 routing metadata와 lookup 비용을 줄일 수 있다.

틀림:
  learned index가 key-value content 자체를 작은 law로 바꾼다는 주장.
  ALEX/LearnedKV의 index 크기 절감을 전체 relation memory 절감으로 세는 주장.

미확인:
  raw 자연언어에서 canonical GLIM proper-part가 relation membership뿐 아니라 predictive value와
  inverse query를 공동생성해 total MDL을 controls보다 줄이는 shared content law가 존재하는지.

판정:
  NO_NEW_HYPOTHESIS__LEARNED_INDEX_COMPRESSES_ROUTING_NOT_RELATION_CONTENT
```

다음 비동형 입력은 `learned route law`가 아니라 `joint generative content law`다.

```text
L_GLIM(raw occurrence, proper-parts, next-loss)
  -> relation membership
  -> predictive value class/distribution
  -> current-query inverse Read

required:
  bounded chunk Compose
  state + law + exceptions + query side information의 total MDL
  proper-part intervention causal effect
  natural nonlocal legal-choice mass >= 5%
  TRUE - best(SHUFFLE,TOKEN) >= 0.03 BPC
```

이 법칙의 자연 구조증거가 나오기 전에는 learned index, CPU 구현, 학습, GPU 이식을 열지 않는다.
