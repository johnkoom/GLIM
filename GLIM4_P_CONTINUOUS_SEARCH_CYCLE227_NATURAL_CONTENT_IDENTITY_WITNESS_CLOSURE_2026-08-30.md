# GLIM4-P 연속탐색 Cycle 227 — 자연 content-identity witness 폐쇄

날짜: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__NATURAL_TWO_SIDED_WITNESSES_SPLIT_INTO_COPY_FEATURE_OR_PARSE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

agreement보다 강하게 source와 later query 양쪽에서 동일한 content identity를 직접 재계산하는 자연표식이
있는가? repeated stem/lemma, anaphora, ellipsis, quotation, definition을 다시 분류했다.

## 관측 가능한 세 부류

### 1. lexical copy/echo

같은 이름·단어·span의 반복은 content identity를 가장 강하게 준다. 굴절형의 shared stem도 부분 identity를
준다. 그러나 exact 반복은 literal/cache/Infini-gram이고, stem normalization은 Cycle74의 morphology
normalizer+ledger다.

기존 자연실측도 causal morphological echo의 GLIM 고유 margin이 SHUFFLE `+0.005760`, TOKEN
`+0.003894 BPC`에 그쳤고 관문 `0.03 BPC`를 넘지 못했다. 같은 suffix 폭·stem rule 재실험은 봉인한다.

### 2. finite feature/anaphoric cue

대명사·생략·agreement·case marker는 성·수·격·화제성·문법역할 같은 feature를 주지만 identity를 하나로
정하지 않는다. 한국어 zero object 연구도 topic marker, syntactic function, distance, discourse salience,
predicate semantic relation을 함께 후보선택 feature로 썼다. 실제 예시에는 antecedent 후보가 2~5개였다.

특히 zero anaphora는 query 쪽에 lexical content 표식 자체가 없다. 따라서 raw GLIM proper-part만으로
source와 query가 같은 content key를 독립 계산할 수 없다. case/honorific marker는 후보 list를 줄일 뿐이고,
최종 선택에는 discourse state, predicate semantics, recency 또는 relation ledger가 필요하다.

### 3. constructional scope

quotation, brackets, explicit definition, ellipsis parallelism은 delimiter·구문경계가 source span을 지정할 수
있다. exact span replay는 copy ledger이고, marker 없는 semantic pair는 parse/alignment가 먼저 필요하다.

strict explicit-definition route는 실제 Write/Read 양성이었지만 낙관 질량 상한이 `0.0291447%`로 일반
`5%` 관문보다 171배 작았다. paired construction을 넓히면 label purity가 먼저 무너졌다.

## CARO 반례의 결정성

CARO는 이 세 부류를 가장 강하게 조합했다.

```text
raw coda intervention
  -> exact role cell
  -> connector carry/clear
  -> direct one-cell Read
```

형식사슬은 실제로 만들어졌지만 1M에서 nonlocal proof mass `0.6561%`, TRUE gain `-0.001561 BPC`,
TRUE-TOKEN `-0.000008 BPC`였고 content를 지우면 오히려 좋아졌다. 이는 표면 form law가 scope와 value
identity까지 전달한다는 가설의 직접 반증이다.

## 여섯 메커니즘

```text
State:       copy rows 또는 feature-filtered discourse candidates 또는 parsed span ledger
Write:       repeated literal/marker/construction으로 candidate를 기록
Compose:     occurrence union + scope/recency update
Read:        exact echo면 direct; feature면 list; construction이면 parsed span lookup
Credit:      next-bit NLL + candidate miss/list/index/ledger bits
LegalOutput: GLIM-C legal normalize
```

여기에는 새로운 shared bidirectional content law가 없다. 각각 Cycle226의 exact key, bounded list,
adaptive/parsed lookup으로 환원된다.

## 근본·형식·공학 판정

```text
근본:
  GLIM proper-part는 allomorph/stem 표면법칙을 싸게 표현하지만 arbitrary referent identity는 철자에 없다.

형식:
  feature agreement는 equivalence class를 만들 뿐 injective occurrence key가 아니다.

공학:
  feature bitmask + recent-candidate ledger는 싸게 구현 가능하나 general semantic selector는 아니다.

generic 부분:
  literal cache, lemma normalization, discourse salience, parser/coreference, inverted index.

GLIM 고유분:
  coda/vowel-conditioned local normalization이며 기존 matched 질량·gain 관문에서 닫혔다.
```

## 판정

```text
맞음:
  자연언어에는 content identity를 주는 exact copy와 후보를 줄이는 finite cue가 모두 있다.
  둘을 efficient GLIM ledger에 넣는 공학은 가능하다.

틀림:
  대명사·case·agreement가 source identity를 유일하게 재생성한다.
  stem/connector 규칙을 더 튜닝하면 봉인된 CARO·morphology 실패와 다른 가설이 된다.

미확인:
  copy·feature·parse가 아닌 raw GLIM-only natural nonlocal identity code.
```

따라서 morphology/anaphora/ellipsis 경로로 코드를 열지 않는다. 다음 탐색은 content identity를 직접 찾는 대신,
identity 없이도 다음비트에 충분한 `relation-type aggregate`가 존재하는지 본다. 이는 arbitrary recall보다 약하지만
일반 prediction에는 충분할 수 있으며, 반드시 matched TOKEN보다 GLIM proper-part가 더 짧아야 한다.

## 1차 출처

- Byun, *Zero Object Resolution in Korean based on ML*:
  https://aclanthology.org/Y15-1050.pdf
- Jeon, *Pronominal Anaphora Resolution in Korean: Effects of Case-marking*:
  https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE11448143

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE74_MORPHOLOGICAL_ROLE_ADDRESS_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE104_NATURAL_PAIRED_SIGNAL_MASS_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE121_CARO_PREREG_2026-08-29.md`
- `GLIM4_P_CARO_1M_VERDICT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE224_NATURAL_REDUNDANT_RELATION_WITNESS_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE226_RECOMPUTE_OR_STORE_ROUTE_TRILEMMA_2026-08-30.md`
