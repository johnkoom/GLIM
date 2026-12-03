# GLIM4-P 연속 탐색 Cycle 275 — growing inventory의 form·behavior 분리 경계

- 날짜: 2026-08-30
- 단계: 문헌·형식·공학 감사
- 실행: 코드 0, 학습 0, CPU/GPU 0
- 종이 후보: `GOWI` (`GLIM Open-World Inventory predictor`)

## 활성 GOAL 카드

~~~text
목표:
  GLIM 문자-비트 직접 치환과 합법 실행·조립이 vector preprocessing으로 소실되지 않으면서,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 general predictor를 찾는다.

이번 비동형 질문:
  fixed alphabet의 상수 compiler 경계를 실제로 깨는 growing word/relation inventory에서
  GLIM proper-part 조립이 새 관계 behavior의 Write address와 later Read query까지 만들며,
  matched character TOKEN보다 sublinear한 total learned state를 주는가.

우회 금지:
  atomic word token table과 GLIM character stream을 비교해 granularity 이득을 만들지 않는다.
  648/667의 unseen-form input prior를 unseen semantic behavior prior로 확대하지 않는다.
~~~

## 먼저 분리해야 할 네 비용

새 type이 계속 나타나는 stream의 총 부호·기억은 최소 다음 네 부분으로 나뉜다.

~~~text
L_total
  = L(form inventory | fixed character compiler)
  + L(behavior map | forms, shared law, context)
  + L(route / occurrence identity / query index)
  + L(data residual | all above)
~~~

GLIM-C는 첫 항에서 양성이 있다. 새 한글 음절·어형은 초중종과 합법 bit program으로 조립할 수 있어 atomic
word row를 미리 만들 필요가 없다. 그러나 character-ID TOKEN도 고정 한글/Unicode alphabet 위에서 임의 길이의
새 단어를 조립한다. 따라서 matched 비교는 `GLIM character stream` 대 `character-ID stream`이어야 한다.
GLIM을 atomic growing word tokenizer와 비교하면 sequence granularity와 codebook 비용이 동시에 달라진다.

핵심 GOAL은 둘째·셋째 항이다. 철자를 짧게 이름 붙이는 법과 그 철자가 어떤 미래분포·관계값을 가지는지는
서로 다른 정보다.

## 정리 1 — form-identical behavior worlds 하한

서로 다른 새 type의 surface form을 `w_1,...,w_V`, GLIM proper-part description을 `g_i`라 하자. 각 type이
`R`개의 predictive behavior 중 하나 `b_i`를 갖는다고 하자.

~~~text
g_i = GLIM(w_i) is fixed for every world.
b_i in {1,...,R} may vary independently.
~~~

surface form과 GLIM compiler trace를 모두 고정해도 behavior vector `(b_1,...,b_V)`에는 `R^V`개의 가능한
world가 있다. form-only learner는 behavior evidence 전에는 이 world들을 구별하지 못한다. 관측 뒤 exact Read를
보장하려면 learned state와 residual이 최소 그 mapping을 구별해야 한다.

~~~text
worst-case exact behavior information >= log2(R^V) = V log2 R bits.
~~~

`b_i`가 독립 uniform이고 type당 허용 오류가 `epsilon`이면 Fano 경계로 다음이 남는다.

~~~text
M_behavior >= V [log2 R - h2(epsilon) - epsilon log2(R-1)].
~~~

이는 GLIM form description이 짧아져도 arbitrary behavior table은 선형으로 남는다는 뜻이다. 하한을 실제로
줄이는 유일한 길은 자연 source가 다음을 만족하는 경우다.

~~~text
H(B | G_TRUE, shared context law) << H(B | G_CTRL, shared context law).
~~~

즉 GLIM proper-part와 behavior 사이에 재사용 가능한 분포법칙이 있어야 한다. 이것은 open-world라는 사실에서
나오지 않으며 자연자료의 matched finite-sample regret로 입증해야 한다.

## 정리 2 — open vocabulary는 곧 open semantic alphabet가 아니다

word type 수가 계속 늘어도 실제 surface string은 고정 character alphabet의 유한열이다. character-level TOKEN은
새 word form을 별도 atomic vocabulary 없이 정확히 나타낼 수 있다.

~~~text
unbounded word inventory
  does not imply
unbounded primitive character alphabet.
~~~

canonical GLIM은 Hangul form의 더 짧은 formula/codebook prior와 legal execution을 줄 수 있다. 그러나 fixed
character TOKEN 앞에 deterministic GLIM compiler를 붙이면 같은 online form 계산을 실행할 수 있다. 따라서
growing word inventory 자체는 Cycle274의 fixed-alphabet simulation 경계를 깨지 않는다. 실제로 새로 자라는 것은
word의 철자보다 corpus가 배운 type behavior, occurrence identity, relation route다.

## 정리 3 — pattern code는 dictionary와 behavior를 없애지 않는다

Orlitsky, Santhanam, Zhang은 unknown 또는 infinite alphabet의 sequence를 `pattern`과 `dictionary`로 분리했다.
pattern은 첫 출현 순서의 index와 equality/repetition 구조이며 alphabet size가 unknown이어도 diminishing redundancy로
부호화할 수 있다. 그러나 원 sequence를 복원하려면 실제 symbol dictionary를 별도로 전달해야 한다.

~~~text
actual sequence = novelty/equality pattern + symbol dictionary.
~~~

이 양성은 open-world에서 `새 type인가`, `몇 번째 type의 반복인가`를 vector 없이 예측할 수 있음을 보인다.
하지만 dictionary의 symbol identity, 그 symbol의 semantic behavior, later query가 요구하는 occurrence route는 pattern에
들어 있지 않다. GLIM은 dictionary의 surface spelling을 구성적으로 보낼 수 있지만 behavior map 하한은 그대로다.

Pitman-Yor process도 old type 대 new type의 확률과 power-law type growth를 일관되게 모델링한다. 그러나 새 type의
실제 값은 base distribution `G0`에서 draw한다. hierarchical Pitman-Yor LM은 context별 count와 backoff base를
공유하는 generic frequency model이다. novelty mass를 예측하는 것과 새 form의 arbitrary semantic behavior를 예측하는
것은 다르다.

## 정리 4 — type key와 occurrence/entity key는 다르다

완전한 surface form은 한 word type의 stable key가 될 수 있다. 그러나 이것은 TOKEN character string도 동일하게
갖는 literal key다. 더구나 같은 form의 두 occurrence나 entity가 서로 다른 relation value를 가지면 GLIM bits는
둘을 구별하지 못한다.

~~~text
same surface form -> same GLIM form key
different occurrences/entities -> possibly different relation values
~~~

개별 occurrence를 읽으려면 position, birth handle, contextual relation graph, provenance, UUID, 또는 candidate ledger가
추가로 필요하다. 현재 prefix에서 unique한 structural description도 미래 duplicate가 생기면 깨지고, extension-stable
canonical point address는 automorphism을 깨는 label 또는 permutation ledger를 요구한다. 이는 Cycle264/265의 경계다.

따라서 `새 type의 철자 key를 조립했다`를 `새 semantic instance의 route를 조립했다`로 승격하면 틀리다.

## GOWI 여섯 메커니즘 감사

~~~text
State:
  GLIM-C legal state
  + seen-form dictionary/trie
  + novelty/equality pattern counts
  + per-type behavior residual
  + occurrence/relation route index
  + optional shared proper-part behavior law.

Write(address,value):
  first appearance에서 form key는 즉시 쓸 수 있다.
  behavior value와 relation role은 그 form만으로 정해지지 않아 관측 뒤 residual에 써야 한다.

Compose(S_A,S_B):
  form trie와 pattern dictionary는 symbol-renaming map을 보존하면 합성 가능하다.
  동일 literal의 type merge와 occurrence identity는 cross-boundary correspondence가 필요하다.
  arbitrary behavior rows는 union/ledger로 남는다.

Read(query,state):
  full form lookup은 가능하지만 matched character TOKEN도 exact 모사한다.
  proper-part prior는 relation behavior의 후보를 줄이는 natural law가 있을 때만 유효하다.
  같은 form의 여러 occurrence 중 하나를 고르려면 별도 route가 필요하다.

Credit:
  novelty/count와 관측 뒤 behavior frequency는 next loss로 학습할 수 있다.
  evidence 전 arbitrary behavior를 맞히거나 observationally identical occurrence를 개별화할 수는 없다.
  law/search/route/residual bits를 모두 prequential cost에 넣어야 한다.

LegalOutput:
  GLIM-C가 exact legal joint character distribution을 만든다.
  form legality는 semantic behavior와 occurrence identity의 누락을 고치지 않는다.
~~~

## 근본·형식·공학 카드

~~~text
근본 구조:
  GLIM은 character-to-bit direct code, C/J/T provenance, prefix-free legal execution,
  unseen legal form composition을 보존한다.

형식:
  form이 고정된 V type의 R-way arbitrary behavior map에는 R^V worlds가 남고,
  exact distinction에는 V log2 R bits가 필요하다.

공학:
  atomic word embedding row를 피할 수 있어도 character stream, behavior rows,
  occurrence route/index, dictionary lookup 비용을 함께 센다.

generic 부분:
  pattern coding, novelty prediction, character dictionary, Pitman-Yor/Good-Turing counts,
  per-type cache와 occurrence index.

GLIM 고유 가능분:
  legal Hangul form의 formula description과, matched controls보다 작은
  behavior-law finite-sample regret 및 route/residual total bits.

현재 확인:
  648/667의 unseen Hangul input cold-start prior뿐이다.

현재 미확인:
  high-mass nonlocal behavior와 later query route가 GLIM proper-part law로 함께 줄어드는가.
~~~

## matched TRUE/SHUFFLE/TOKEN 관문

세 arm은 같은 고정 character alphabet, word boundary, occurrence sites, equality pattern, dictionary capacity,
behavior residual budget, route/index budget, search bits를 가져야 한다. TOKEN은 atomic word vocabulary가 아니라
character-ID stream이어야 한다.

~~~text
필수 통과:
  covered nonlocal legal-choice mass >= 5%
  TRUE local/body improvement >= 0.05 BPC
  TRUE - SHUFFLE >= 0.03 BPC
  TRUE - TOKEN >= 0.03 BPC
  L(law + form dictionary + behavior residual + route/index + search)_TRUE
    < matched controls
~~~

648/667은 unseen input representation 사건의 양성이지 behavior/route 관문의 양성이 아니다. Cycle53의 relational
extension, Cycle58의 arbitrary map bound, Cycle250의 query-function code, Cycle264/265의 address persistence가 그대로
적용된다.

## 과거 실패사 환원

| 가까운 계열 | 이번 후보와 같은 부분 | 판정 |
|---|---|---|
| 648/667, Cycle53 | unseen form cold-start | input prior만 보존, relation behavior 확대 금지 |
| HBR-KT Cycle148 | form prior가 type/class state를 만든다 | runtime Read가 token class lookup이면 소실 |
| Cycle153/249 | proper-part behavior law의 finite-sample regret | 현재 자연 비국소 양성 없음 |
| Cycle58/155 | arbitrary address-value map information | behavior residual 선형 하한 반복 확인 |
| Cycle250 | value뿐 아니라 query-answer function 비용 | route/index를 공짜로 제거할 수 없음 |
| Cycle264/265 | open-world point identity | identical form과 future duplicate에 persistent point key 없음 |
| Cycle274 | fixed alphabet recoding simulation | word inventory growth도 fixed character stream 위에 있음 |

GOWI는 open vocabulary를 이유로 새 relation block을 재실험하는 후보가 아니다. growing inventory에서 무엇이 실제로
줄고 무엇이 선형으로 남는지 분리한 형식 경계다.

## 최종 판정

~~~text
State       = FORM_AND_PATTERN_PASS / BEHAVIOR_AND_ROUTE_GROW
Write       = PASS_FOR_FORM_KEY / FAIL_FOR_UNOBSERVED_ARBITRARY_BEHAVIOR
Compose     = PASS_FOR_FORM_DICTIONARY_WITH_RENAMING / RELATION_ROUTE_NEEDS_CORRESPONDENCE
Read        = TYPE_LITERAL_LOOKUP_PASS / OCCURRENCE_SELECTIVE_READ_FAIL_WITHOUT_ROUTE
Credit      = PASS_AFTER_BEHAVIOR_EVIDENCE / NO_COLD_START_SEMANTIC_IDENTIFICATION
LegalOutput = PASS_BY_GLIM-C

F1-F14 repetition = NO_NEW_RUN
open-word form composition = VALID_BUT_CHARACTER-TOKEN-MATCHABLE
pattern/novelty compression = VALID_GENERIC_POSITIVE
sublinear arbitrary behavior memory = REFUTED_IN_GENERAL
raw GLIM nonlocal behavior ownership = NOT_ESTABLISHED
READY_FOR_APPROVAL = NO
~~~

판정문:

~~~text
NEW_GROWING_INVENTORY_FORM_BEHAVIOR_SEPARATION_BOUND__A_FIXED_COMPOSITIONAL_CHARACTER_COMPILER_CAN_NAME_UNBOUNDED_WORD_FORMS_WITHOUT_AN_ATOMIC_WORD_CODEBOOK__A_MATCHED_CHARACTER_TOKEN_STREAM_HAS_THE_SAME_OPEN_VOCABULARY_PROPERTY__FOR_V_NEW_TYPES_WITH_R_ARBITRARY_PREDICTIVE_BEHAVIORS_THERE_ARE_R_TO_THE_V_FORM_IDENTICAL_WORLDS_AND_ANY_EXACT_LEARNER_NEEDS_V_LOG2_R_ADDITIONAL_BEHAVIOR_BITS__PATTERN_CODES_COMPRESS_NOVELTY_AND_EQUALITY_STRUCTURE_BUT_REQUIRE_A_DICTIONARY_TO_RECOVER_SYMBOL_IDENTITIES__IDENTICAL_SURFACE_FORMS_CANNOT_SUPPLY_OCCURRENCE_OR_ENTITY_KEYS__EXISTING_648_667_ONLY_PROVE_INPUT_COLD_START__RELATIONAL_EXTENSION_REPEATS_CYCLE53_58_250_264_265__NO_READY_CANDIDATE
~~~

GOWI의 form compiler와 novelty-pattern coder는 유효한 부품으로 보존한다. 그러나 GLIM 고유 general predictor의
behavior Write·selective Read·route를 만들지 못하므로 코드·학습·CPU/GPU를 열지 않는다.

## 다음 비동형 감사

새 type의 behavior를 form 하나에서 추측하는 경로는 닫혔다. 다음에는 type population 전체에서 배운 law가 새
type으로 transfer되는 `conditional base-measure meta prediction`을 감사한다. 단순 CRP/HBR partition prior나
form-only semantics는 반복 금지한다.

~~~text
핵심 질문:
  과거 여러 type의 context-behavior observations로 학습한 hyper-law가
  새 type의 GLIM proper parts를 covariate로 받아 behavior residual을 줄이는가.

반드시 분리할 것:
  - novelty mass/frequency prediction 대 semantic behavior prediction
  - generic character/morpheme covariate 대 canonical GLIM proper-part ownership
  - type-level transfer 대 occurrence-level route
  - hyper-law description/search bits 대 saved behavior residual bits

종이 통과조건:
  form을 고정한 permutation worlds에서 어떤 source-family restriction이 world 수를 줄이는지 명시하고,
  그 restriction이 supplied label이 아니라 raw next-choice observations로 식별되며,
  Cycle146/148 CRP-HBR 및 Cycle153/249 regret criterion과 다른 online Write/Read 불변량을 보여야 한다.
~~~

새 불변량이 없으면 다음 주기는 `NO_NEW_HYPOTHESIS__META_PRIOR_REPEAT`로 닫는다.

## 1차 출처

- Orlitsky, Santhanam, Zhang, *Universal Compression of Memoryless Sources Over Unknown Alphabets*:
  https://www.itsoc.org/publications/papers/universal-compression-of-memoryless-sources-over-unknown-alphabets
- Shamir, *Universal Lossless Compression with Unknown Alphabets — The Average Case*:
  https://arxiv.org/abs/cs/0603068
- Teh, *A Hierarchical Bayesian Language Model based on Pitman-Yor Processes*:
  https://aclanthology.org/P06-1124/

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_01_최종판정.md`
- `GLIM3_704_706_근본공학감사.md`
- `GLIM4_EFFICIENCY_GOAL_COMPLETION_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE53_OPEN_WORLD_RELATION_COLD_START_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE58_LEFT_INVERSE_BINDING_INFORMATION_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE146_HBR_KT_PARTITION_PRIOR_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE148_HBR_KT_TOKEN_SIMULATION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE153_MORPHEME_JAMO_GRANULARITY_REGRET_BARRIER_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE249_FORM_OWNERSHIP_NONLOCALITY_MASS_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE250_QUERY_SET_CONDITIONAL_LEDGER_CODE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE264_SINGLETON_DESCRIPTION_OPEN_WORLD_PERSISTENCE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE265_EXTENSION_CONSISTENT_CANONICAL_ADDRESS_IMPOSSIBILITY_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE274_ALGORITHMIC_DESCRIPTION_STREAMING_SIMULATION_BOUND_2026-08-30.md`
