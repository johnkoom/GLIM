# GLIM4-P 연속탐색 Cycle 224 — 자연 redundant relation witness 감사

날짜: 2026-08-30  
판정: `NATURAL_REDUNDANCY_EXISTS__FINITE_FEATURE_OPTIONAL_TOKEN_VISIBLE_AND_NOT_GENERAL_CONTENT_CODE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 대상

Cycle223이 요구한 `redundant relation witness code`를 자연언어의 agreement, concord, honorific,
호응구문, 모음조화에서 찾는다. 같은 관계 feature가 source와 later query 주변에 반복되면 두 view가
같은 key를 독립 복구할 수 있다.

## 실제 양성

한국어 subject honorific에는 honorific subject form `-께서`와 verbal suffix `-(으)시-`가 양쪽 표식으로
나타나는 경우가 있다. 실험언어학 연구도 `-시-`가 honorifiable subject와의 장거리 retrieval cue로
처리된다는 증거를 준다. 일반적으로 agreement/concord는 성·수·격·높임 같은 finite feature를 여러
위치에 중복 표지한다.

따라서 natural language에 redundant relation witness가 전혀 없다는 주장은 틀리다.

## 일반 key가 되지 않는 이유

1. 한국어 `-시-`는 obligatory exact agreement가 아니다. honorifiable subject가 있어도 생략 가능하고,
   topic·subject·interlocutor·implicit nominal 및 화용적 지위가 target에 관여한다.
2. 표식 `께서`, `시`는 whole token에서도 직접 보인다. 자모 proper-part만이 원인이 아니다.
3. 복구되는 값은 HONORIFIC/NUMBER/GENDER 같은 작은 feature class이지, 어느 occurrence의 임의 content인지가
   아니다.
4. 같은 feature를 가진 entity가 여러 개면 query 후보가 충돌한다. identity를 추가하면 exact entity ledger,
   parser/coreference, vector selector 중 하나가 필요하다.
5. 모음조화·의태어·allomorph는 canonical GLIM ownership이 더 강하지만 local/narrow mass 경계가 이미
   Cycle86·93·98에서 닫혔다.

## value-bearing route 반례

같은 높임 feature를 가진 두 사람 `A,B`가 active context에 있다고 하자.

```text
code(A) = code(B) = HON
query marker = -시-
```

redundant agreement code는 `HON`까지 오류교정하지만 `A`와 `B` 중 어느 value row를 읽을지 정하지 못한다.
즉 feature agreement와 occurrence binding은 다르다.

## 여섯 메커니즘

```text
State:       finite agreement feature + optional active entity ledger
Write:       source marker에서 feature를 기록
Compose:     agreement constraints/finite feature union
Read:        target marker에서 feature-compatible rows만 Gather
Credit:      agreement marker next-bit NLL
LegalOutput: GLIM-C legal normalize
```

feature-compatible 후보를 줄이는 보조 route는 가능하지만, arbitrary content identity까지 넣으면 ledger/parser가
실제 Gather를 소유한다.

## 근본·형식·공학 판정

```text
근본:
  allomorph·모음조화 일부는 GLIM proper-part가 직접 필요하지만, 높임/성/수 표식은 TOKEN-visible이다.

형식:
  finite feature code는 noise correction과 candidate filter를 제공하나 injective content key가 아니다.

공학:
  bitmask feature filter는 싸지만 general relation row 수를 sublinear하게 보장하지 않는다.

generic 부분:
  agreement/concord feature tracking, finite-state filter, entity ledger.

GLIM 고유분:
  coda/vowel-conditioned allomorph sharing이며 local/narrow gate 밖으로 확대할 증거가 없다.
```

## 판정

```text
맞음:
  언어에는 양쪽에서 같은 finite relation feature를 복구하는 redundant witness가 있다.

틀림:
  agreement code가 arbitrary source value의 identity를 복구한다.
  `-시-`/agreement를 GLIM 고유 general semantic route로 승격한다.

미확인:
  finite feature filter와 별도로 occurrence identity를 raw GLIM에서 재생성하는 자연 code.
```

높임·agreement·harmony 실험은 다시 열지 않는다. 다음은 exact one-key가 아니라 query가 작은 candidate list를
복구하는 list-decoded common route가 pair/noise 문제를 완화하는지 감사한다.

## 1차 출처

- Lee, Huh & O'Grady, *Korean Subject Honorifics: An Experimental Study*:
  https://doi.org/10.1016/j.pragma.2017.06.001
- Kwon et al., *Proximity and Same Case Marking Do Not Increase Attraction Effect in Comprehension*:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC6562500/
- Kim, *Allocutive Agreement in Korean under Cyclic Agree*:
  https://journals.linguisticsociety.org/proceedings/index.php/PLSA/article/view/4543
- Park, *The Korean Honorific Marker -si- as the Head of the Empathy Phrase*:
  https://doi.org/10.21296/jls.2019.9.90.93

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE86_NATURAL_CERTIFICATE_OWNERSHIP_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE93_TIER_SKIP_SUBREGULAR_STATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE98_KOREAN_HARMONY_MASS_UPPER_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE169_RAW_GRAMMAR_LAW_FIT_VS_ALGEBRA_BIRTH_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE218_CORRELATIVE_PAIR_VALUE_CARRIER_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE223_NOISY_COMMON_KEY_DISTILLATION_BOUND_2026-08-30.md`
