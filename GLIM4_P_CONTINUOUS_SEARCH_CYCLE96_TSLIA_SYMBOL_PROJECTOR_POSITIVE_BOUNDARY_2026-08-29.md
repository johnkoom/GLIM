# GLIM4-P 연속 이론탐색 96차 — TSLIA 기호 projector 양성과 경계

> 후속 교정: Cycle97에서 TSL/ITSL은 succinct shared factor이지만 fixed alphabet·k·m 아래
> finite-state quotient임을 확인했다. 일반 의미상태의 비동형 후보가 아니다.

작성일: 2026-08-29  
상태: `WRITE_FILLED_FOR_FIXED_EVENT_ALPHABET__GENERAL_LM_GATE_FAILS`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 95차의 과잉표현 교정

`projector를 raw stream에서 학습할 수 없다`는 일반명제는 틀리다. Jardine & Heinz의
2TSLIA는 고정 alphabet과 `k=2`에서 positive strings만으로 tier subset과 허용 tier bigram을
비열거·다항시간에 함께 학습한다. 2024 online ITSL learner는 local input context에 의존하는
tier membership까지 확장한다.

정확한 경계는 다음이다.

```text
배울 수 있음:  주어진 유한 alphabet 안에서 어떤 symbol/context가 tier에 올라가는가
배울 수 없음:  raw symbol substring을 새 morpheme/object/predicate alphabet으로 발명하는 것
```

Cycle95의 `raw bit -> morph event projector 미정`은 후자를 뜻한다. 전자는 이번 양성으로 채운다.

## GLIM으로 직접 내린 상태대수

GLIM-C가 문자를 canonical proper-part event alphabet `E_G`로 무손실 전개한다고 하자.

```text
State_t = last event in learned tier T subset E_G
Write   = positive paths에서 salience T와 allowed pairs A subset T x T 갱신
Compose = non-tier event는 identity, tier event는 last-event 치환
Read    = (State_t, candidate event) in A 검사
Credit  = legal factor MDL 또는 pair count next-loss
Output  = GLIM-C inverse legal character assembly
```

`|E_G|`와 k가 고정이면 grammar row 수는 corpus 문맥 수가 아니라 `O(|E_G|^2)`로 묶인다.
이는 LCC suffix ledger와 다른 진짜 작은 상태/규칙 양성이다. 확률 count의 정밀도는
`O(|E_G|^2 log n)`이지만 relation row가 n과 함께 생기는 구조는 아니다.

## 왜 아직 일반 GLIM-P가 아닌가

2TSLIA 보장은 target 전체가 정확한 단일 TSL2 language라는 조건이다. 원 논문도 자연 corpus에서
다음 문제를 명시한다.

```text
exceptions/noise
local dependency가 tier 추론에 필요한 정보를 가림
서로 다른 multiple tiers의 교집합
```

2024 online ITSL 평가는 인공언어 well-formedness completeness이며, stochastic full-LM BPC나
한국어 TRUE/SHUFFLE/TOKEN 대조가 아니다. ITSL은 projector를 m-local context로 늘리지만 여전히
고정 유한 feature law이며 occurrence identity·predicate scope를 만들지 않는다.

한국어에서는 canonical 자모 feature와 직접 맞는 대표 비국소 규칙인 모음조화가 약하고 제한적으로
생산적이다. 형태소 순서에 TSL을 쓰려면 여전히 형태소 alphabet/경계가 먼저 필요하다.

## 성공원인에서 나온 허용 가설

```text
가설:
  canonical GLIM proper-part event alphabet은 matched SHUFFLE/TOKEN보다
  자연 장거리 음운 tier를 더 짧은 factor description과 적은 sample로 식별한다.

성공원인:
  TSLIA의 free insertion/deletion salience test + GLIM의 고정 음운 proper-part.

반증:
  natural support <5%, local incremental <0.05 BPC,
  TRUE-SHUFFLE 또는 TRUE-TOKEN incremental <0.03 BPC면 폐기.
```

이 가설은 형식적으로 완성됐지만 기존 far-bit stored gain `+0.003492 BPC`와 현대 한국어 harmony
증거가 사전관문보다 너무 작다. 따라서 가설 기록만 허용하고 구현·GPU는 금지한다.

## 여섯 메커니즘 판정

```text
State:       fixed event alphabet의 last tier event로 완성
Write:       TSLIA salience/factor update로 symbol-level 완성
Compose:     skip/replace monoid로 완성
Read:        legal feature transition은 완성
Credit:      MDL/count next-loss 가능
LegalOutput: GLIM-C inverse assembly 가능

결손:
  일반 의미 occurrence identity, raw morpheme/predicate invention, 자연 고질량 증거
```

## 판정

```text
맞음:
  GLIM 고정 event alphabet 안의 tier projector는 무벡터·비장부 학습연산으로 정의된다.

틀림:
  이 결과가 raw 형태소/의미 객체 발명이나 일반 LM 성능을 보장한다.

미확인:
  canonical GLIM이 matched control보다 자연 비국소 tier의 표본복잡도를 충분히 낮춘다.
```

최종 상태는
`WRITE_FILLED_FOR_FIXED_EVENT_ALPHABET__GENERAL_LM_GATE_FAILS`.

TSLIA 양성은 보존한다. 그러나 같은 family의 k·tier·local-context 튜닝은 하지 않는다. 다음 탐색은
이 작은 feature-law 상태를 일반 언어의 고질량 관계로 올리는 데 필요한 `새 event alphabet 발명`을
parse ledger나 vector latent 없이 수행하는 비동형 연산만 본다.

## 문헌

- Jardine & Heinz, `Learning Tier-based Strictly 2-Local Languages`, 2016:
  https://aclanthology.org/Q16-1007/
- De Santo, `Online Learning of ITSL Grammars`, 2024:
  https://aclanthology.org/anthology-files/pdf/scil/2024.scil-1.23.pdf
- Jo, `Korean vowel harmony has weak phonotactic support and has limited productivity`, 2024:
  https://doi.org/10.1017/S0952675724000071

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE70_NATURAL_REGULARITY_LOCALIZATION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE93_TIER_SKIP_SUBREGULAR_STATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE94_TIER_IDENTITY_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE95_RAW_KOREAN_TSL_GROUNDING_GAP_2026-08-29.md`
