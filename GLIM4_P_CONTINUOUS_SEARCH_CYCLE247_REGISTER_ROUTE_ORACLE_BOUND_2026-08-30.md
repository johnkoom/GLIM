# GLIM4-P 연속탐색 Cycle 247 — register route의 oracle 경계

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__REGISTER_ROUTES_REQUIRE_TEACHER_NEURAL_GEOMETRY_OR_PREFIX_LABELS`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
GLIM_P_READY_FOR_APPROVAL = NO
```

## 질문

Cycle246의 제4 양성을, arbitrary GLIM span을 register에 저장하고 learned reversible transducer가 source와
later query에서 같은 register route를 계산하는 방식으로 만들 수 있는가?

## 최신 양성의 실제 전제

### scalable register-automata learning

2026 `SL^lambda`는 finite-index data language의 register automaton을 학습한다. 그러나 active learning이며
minimally adequate teacher가 membership query와 equivalence query에 답하고, 틀린 hypothesis에는
counterexample을 준다. classification tree도 이 query 답으로 prefix를 location equivalence class로 나눈다.

- https://doi.org/10.1007/s10817-026-09758-9

즉 arbitrary data value의 equality·inequality를 register로 다루는 형식은 성립하지만, raw passive next-bit
stream이 relation location과 register update를 자생시킨다는 결과가 아니다.

### FST induction

2026 neural FST induction은 morphology·grapheme-to-phoneme·historical normalization에서 unweighted FST를
만들지만, state partition은 먼저 학습한 RNN hidden-state geometry에서 얻는다.

- https://arxiv.org/abs/2601.10918

FST 결과물만 symbolic일 뿐 route를 발견한 주체는 continuous neural state다.

### passive one-counter learning

2025 OPNI는 passive state merging으로 one-counter automata를 배울 수 있지만 accepted/rejected word와 함께
**모든 prefix의 counter value**를 관측한다. active wrapper는 다시 query loop를 쓴다.

- https://arxiv.org/abs/2509.05762

GLIM-C가 모든 prefix의 code parser state를 주는 것은 맞다. 그러나 그것은 문자 내부 합법조립 counter지
문장 relation의 entity·scope·content counter가 아니다.

### entity string transformation

unsupervised string-transformation entity consolidation은 높은 정밀도를 냈지만 100개의 human yes/no query로
변환을 골랐다.

- https://arxiv.org/abs/1709.10436

이는 form 변환과 entity identity의 의미 일치를 외부 query가 판정한 사례다.

## GLIM 이식의 최강형과 환원

```text
State:
  finite control + K arbitrary GLIM-span registers + transform rule bank + exception ledger

Write:
  source event에서 raw span을 register에 저장

Compose:
  register renaming, finite-control transducer composition, exception union

Read:
  later query에 inverse transform을 적용해 equal register 선택

Credit:
  next-bit NLL + rule/register/exception description bits

LegalOutput:
  GLIM-C legal normalization
```

형식은 완성 가능하다. 그러나 어떤 source를 어느 register에 쓰고 어떤 later span이 같은 entity/relation인지
학습하는 정보원은 다음으로 환원된다.

| 정보원 | 환원 |
|---|---|
| exact raw equality | register/cache/exact posting |
| repeated edit script | Cycle232 morph rewrite; 의미 일치 미보장 |
| future predictive equivalence | WFA/PSR/vector/program search |
| membership/equivalence/counterexample | 외부 teacher |
| RNN hidden geometry | 금지된 vector route |
| prefix counter label | supplied semantic state; GLIM-C에는 local parser state만 있음 |

## 제4 양성 관문과 대조

```text
two-sided observable event     미충족: teacher/equality/edit가 필요
arbitrary occurrence content   register가 충족 가능
predictive elimination         query teacher가 있으면 가능, passive raw에서는 미확인
bounded Gather                 register 수 K에서 가능하나 초과 relation은 ledger 성장
GLIM ownership                 local parser·morph transform 밖 nonlocal evidence 없음
```

register는 content 보존 문제를 해결하지만 relation route 학습 문제를 해결하지 않는다. 이는 Cycle35·74·232의
결론을 2026 active-learning 결과로 재확인한 것이다.

## 근본·형식·공학 카드

```text
근본 구조:
  GLIM span은 가역 bit value로 register에 직접 저장할 수 있고 LegalOutput도 보존된다.

형식 계약:
  bounded K에서는 register renaming과 transducer Compose가 가능하다.
  K를 넘는 동시 relation은 spill ledger 또는 정보손실을 요구한다.

공학 경로:
  equality guard와 packed register는 vector similarity보다 싸다.
  하지만 route teacher와 spill/exception 비용을 숨길 수 없다.

generic 부분:
  register automata, FST, state merging, active membership/equivalence query.

GLIM 고유분:
  canonical code parser state와 local morph edit의 작은 회로화.

미확인 주장:
  raw next-bit만으로 nonlocal register location·write·inverse query를 공동식별한다.
```

## 판정

새 `READY_FOR_APPROVAL` 후보는 없다. register/FST 수·guard·state-merging 노브를 바꾼 코드는 열지 않는다.
다음 탐색은 teacher query를 대체할 실제 raw two-sided counterexample이나, register location을 target 전에
직접 드러내는 자연 관측만 대상으로 한다.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE35_REGISTER_OPERATOR_PARSE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE74_MORPHOLOGICAL_ROLE_ADDRESS_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE232_RELATION_PRESERVING_TRANSFORMATION_REPEAT_BLOCK_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE246_VERIFIED_POSITIVE_TRICHOTOMY_2026-08-30.md`
