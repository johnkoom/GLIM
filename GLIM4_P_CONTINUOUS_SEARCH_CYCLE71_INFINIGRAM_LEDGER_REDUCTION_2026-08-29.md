# GLIM4-P 연속 이론탐색 71차 — Infini-gram 무벡터 거대장부 환원

작성일: 2026-08-29  
상태: `LARGE_LEDGER_PARAMETER_TRADEOFF_STRONGLY_VALIDATED__SEMANTIC_QUERY_NOT_SOLVED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_71
```

## 새 외부 양성

2024 `Infini-gram`은 dense embedding이나 neural hidden 없이, 최대 5조 token 말뭉치의 suffix
array에서 현재 prompt의 **가장 긴 관측 suffix**를 찾아 다음 token count를 읽는다.

논문이 보고한 핵심은 다음과 같다.

- human-written next token과 전체 `47%` agreement.
- effective `n>=16`이면 agreement `>75%`.
- sparse estimate는 전체 token의 절반 이상을 덮고 agreement 약 `75%`.
- index는 원문 token당 `7 bytes`; 1.4조 token 판은 disk 약 `10 TB`.
- infinity-gram LM query는 평균 `200 ms` 이내, GPU 없이 disk index로 실행.

이는 사용자 가설의 강한 외부 실증이다.

```text
학습 파라미터를 거의 두지 않고
거대한 exact corpus memory + 작은 lookup algorithm만으로도
자연언어 next-token 예측의 상당 부분을 담당할 수 있다.
```

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM 비트를 보존하며 동적 의미·문맥 관계를 선택 읽기하는 고유 일반 예측기관.

미해결 병목:
  strong local GLIM prior를 넘어서는 nonlocal semantic address/query.

후보가 병목을 바꾸는 주장:
  고정 order64 대신 corpus 전체의 최장 raw GLIM suffix를 exact query로 사용한다.

직접 측정값:
  standalone BPC, effective context length, TRUE/SHUFFLE/TOKEN 증분,
  index bytes/character, query latency와 zero-mass rate.

범위 이탈 방지:
  분석·검색 응용이 아니라 다음 legal GLIM choice 예측을 감사한다.
```

## GLIM으로 옮긴 종이식

```text
State:
  persistent raw GLIM corpus tape D, suffix array SA(D), current legal prefix.

Write(address,value):
  address = 관측 raw GLIM suffix, value = 그 뒤 raw GLIM choice bit.

Compose(S_A,S_B):
  corpus shard index의 count union; 경계 suffix는 원문 tape로 복원.

Read(query,state):
  현재 history의 가장 긴 corpus-observed suffix interval을 이분탐색하고 successor count 조회.

Credit:
  gradient가 아니라 exact occurrence count와 longest-match backoff.

LegalOutput:
  successor bit count를 GLIM-C legal branch와 교차하고, miss는 order20/LCC로 backoff.
```

raw occurrence provenance, address/value 분리, vector-free point query는 모두 가능하다.

## 성공원인

1. 모든 지식을 작은 weight에 압축하지 않고 원문 datastore에 남긴다.
2. `n`을 미리 고정하지 않아 exact 반복이 길면 그 전체를 query로 쓴다.
3. count table을 전부 materialize하지 않고 suffix array 하나로 implicit n-gram을 읽는다.
4. sparse exact match가 있는 사건과 일반 backoff가 필요한 사건을 분업한다.

이 네 원리는 GLIM4-01/LCC의 성공과도 일치한다.

## 결정적 환원

그러나 state invariant는 새 semantic relation이 아니라

```text
current history와 literal하게 동일한 가장 긴 과거 suffix의 occurrence interval
```

이다. 이는 GLIM4-01 order64, PPM/CTW, LZ, suffix ledger의 무제한 corpus-scale 구현이다.

1. full-character sequence의 exact equality는 일대일 TOKEN 재부호화에서도 그대로다.
2. raw GLIM bit suffix는 local partial sharing을 더할 수 있으나 그 고유분은 이미 LCC가
   `+0.085248/+0.107285 BPC`로 측정했다. 새 관계대수는 아니다.
3. 논문은 infinity-gram 단독 확률에 zero가 있어 standalone perplexity를 계산하지 않았고,
   실제 perplexity 개선은 neural LM과 interpolation해서 얻었다.
4. 논문 자체도 entity name의 첫 token 같은 factual recall에는 contextualization 부족으로
   약하다고 분석했다. 긴 literal match는 nonlocal 의미 query와 다르다.
5. 5조-token 성공의 물리대가는 10TB급 index다. parameter 수는 작지만 total model storage가
   작다는 뜻은 아니다.

## 과거 실패 환원

| 새 요소처럼 보이는 것 | 실제 상태 불변량 | 기존 계열 |
|---|---|---|
| unbounded context | longest exact suffix | PPM/CTW/LZ/order64 확장 |
| suffix array | exact occurrence interval index | ledger의 공학적 재표현 |
| 5T scale | 더 큰 persistent D | 장부 규모 확대 |
| neural interpolation | dense model이 miss/semantics 담당 | generic hybrid |

따라서 `GLIM suffix array`를 새 번호로 구현하면 봉인된 exact-context 장부의 스케일·자료구조
수리판이다.

## 근본·형식·공학 카드

- 근본 구조: raw GLIM suffix와 legal branch는 직접 쓸 수 있다.
- 형식 계약: exact provenance, suffix count, legal mass는 보장 가능하다.
- 공학 경로: implicit table과 disk lookup은 장부 materialization보다 유리할 수 있으나 `7 bytes/token`이다.
- generic 부분: suffix array, longest exact match, count/backoff.
- GLIM 고유분: local partial-code prior뿐이며 nonlocal semantic ownership은 없음.
- 미확인 주장: 1M~50M에서 suffix array가 LCC나 Transformer를 품질·효율로 이긴다는 것.

## 판정

```text
맞음:
  큰 장부로 학습 파라미터를 획기적으로 줄이고도 상당한 자연언어 예측을 할 수 있다.

틀림:
  그것이 곧 의미관계 일반화이며 total model memory도 작다는 주장.

판정:
  BLOCKED_REPEAT__INFINIGRAM_IS_UNBOUNDED_EXACT_SUFFIX_LEDGER
```

코드·학습·GPU는 열지 않는다. 다만 이 문헌은 `작은 parameter + 큰 D` 방향을 추측이 아니라
대규모 자연자료 양성으로 올렸다. 다음 후보는 exact suffix miss에서도 작동하고, literal match
길이가 아니라 explicit relation intervention으로 성과가 사라져야 한다.

## 외부 근거

- https://arxiv.org/abs/2401.17377

## 내부 근거

- `GLIM4_01_최종판정.md`
- `GLIM4_LCC_FINAL_ALGORITHM_SPEC_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE31_DYNAMIC_MARKOV_CODING_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE54_COMPILER_REINVESTMENT_CEILING_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE70_NATURAL_REGULARITY_LOCALIZATION_2026-08-29.md`
