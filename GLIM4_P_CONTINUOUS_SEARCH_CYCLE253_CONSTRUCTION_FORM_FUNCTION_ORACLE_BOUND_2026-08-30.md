# GLIM4-P 연속탐색 Cycle 253 — Construction form-function의 의미 oracle 경계

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__CONSTRUCTION_FORM_CAN_BE_INDUCED_FROM_SEQUENCE_BUT_FUNCTION_REQUIRES_BOUNDARY_REWARD_PRETRAINED_ASSOCIATION_OR_ANNOTATED_SLOTS`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
목표:
  raw GLIM 문자-비트를 vector embedding으로 소실하지 않고,
  말뭉치의 동적 의미·문맥 관계를 learner가 학습하고 exact ledger가 보존하며
  current query가 필요한 관계만 선택 읽는 일반 predictor를 만든다.

현재 병목:
  target-before source/query route cue가 없으면 latent class·graph·memory row가 식별되지 않는다.

이번 비동형 질문:
  언어학의 form-function construction을 discrete rule+exception ledger로 배우면
  semantic route를 vector 없이 raw sequence에서 출생시킬 수 있는가.
```

## 성공원리에서 출발한 이유

Construction Grammar의 단위는 고정 단어만이 아니라 lexical·syntactic slot을 가진 form-function pair다.
성공한다면 사용자의 역할분리와 정확히 맞는다.

```text
learner = 여러 표면 instance에 재사용되는 construction law와 slot route
ledger  = lexical fill, occurrence value, idiom과 예외
compiler = slot 결과를 legal GLIM 문자로 조립
```

이는 단순 word similarity vector보다 symbolic하다. 또한 surface sequence를 평균 벡터 하나로 섞지 않고
형식, slot, value를 분리할 수 있다는 점은 보존할 가치가 있다.

## 후보 A — minimal sequence-memory grammar induction

Jon-And & Michaud(2024)는 짧고 유연한 sequence memory, chunk reuse, reinforcement learning만으로 artificial
language의 sentence boundary를 식별하고 parsimonious tree를 유도했다. 빈번하고 informative한 multi-word
chunk를 재사용한다는 양성은 `증거 보존 + 재사용 law + 작은 ledger` 원리와 맞는다.

그러나 논문은 다음을 직접 제한한다.

```text
training signal = 별도 Boolean sentence-boundary sequence
data            = small artificial languages
formal meaning  = 모델링하지 않음
natural LM      = 평가하지 않음
```

즉 form chunk는 유도했지만 function/meaning address는 없다. boundary reward를 raw next-bit credit로
바꾸면 adaptor grammar, chunking, CTW/PPM, grammar ledger 계열이며 이미 닫혔다.

## 후보 B — CxGLearner + CoELM

Xu et al.(2024)은 corpus에서 construction inventory를 자동 추출하고 이를 generative LM의 inductive bias로
주입해 여러 benchmark를 개선했다. 인접 빈도만 보는 고전 construction mining보다 긴 slot association을
평가한다는 성공은 실제다.

하지만 긴 association과 construction semantics를 얻는 정보 경로는 raw symbolic sequence가 아니다.

```text
slot abstraction:      lexical + syntactic hierarchy, XPOS 사용
association estimator: pretrained GPT-based LM
semantic comparison:   representation + cosine similarity
use in predictor:      construction token을 vector embedding으로 추가
body:                  decoder-only neural LM
```

저자도 ASE가 pretrained GPT로 slot association을 평가한다고 명시하고, construction inventory의 해석성을
위해 language-specific XPOS hierarchy를 쓴다고 제한한다. 따라서 construction이 semantic route를 만든 것이
아니라 pretrained vector body와 annotated slot system이 route 후보를 공급했다.

## 후보 C — CxGGEC

Cao et al.(2025)은 CxGLearner inventory, noise-tolerant construction prediction LM, construction-masked parallel
data로 grammatical error correction을 개선했다. 그러나 corpus에 POS tag를 붙이고, BART/T5 기반 predictor와
ground-truth correction pair를 사용하며, construction 자체도 새 embedding token으로 추가한다.

이는 응용 성공이고 다음 세 oracle을 동시에 받는다.

```text
syntactic slot oracle = POS tagger
construction oracle   = pretrained LM + inventory
function credit       = parallel corrected sentence
```

현재 GLIM-P의 passive raw next-bit route birth 근거가 아니다.

## 최강 GLIM 이식과 환원

외부 POS·PLM을 모두 제거한 최강형은 다음이다.

```text
1. raw GLIM substring/chunk 후보를 만든다.
2. 같은 continuation law를 가진 slot들을 discrete construction으로 묶는다.
3. construction key에 future legal-choice count를 쓰고 예외만 ledger에 남긴다.
4. current prefix와 match하는 construction만 읽는다.
```

하지만 후보 생성과 의미 정의를 펼치면 기존 계열로 정확히 갈린다.

| construction 정의 | 환원 |
|---|---|
| exact/frequent substring | trie, adaptor grammar, PPM/CTW, grammar ledger |
| 같은 future distribution | CSSR, predictive quotient, HMM/WFA |
| slot feature conjunction | Tsetlin/Boolean clause/BDD |
| variable-bearing form | anti-unification, ILP, program search |
| pretrained association | vector semantic router |
| supplied POS/dependency | parser/schema oracle |

Construction이라는 언어학 이름은 missing term structure와 selector를 대신하지 않는다. 특히 idiomatic
function은 개별 구성요소 의미에서 합성되지 않으므로, text-only predictor가 그 function을 보존하려면
construction ID별 predictive behavior 또는 explicit value를 결국 저장해야 한다.

## 여섯 메커니즘 감사

```text
State:
  construction law inventory + slot/value exception ledger는 정의 가능.
  raw sequence-only 문헌에는 semantic function state가 없음.

Write(address,value):
  supplied construction match가 있으면 가능.
  raw GLIM에서 slot boundary·role·function address를 함께 낳는 Write는 없음.

Compose(S_A,S_B):
  fixed inventory 아래 count/exception union은 가능.
  segment boundary를 넘는 새 construction discovery는 global remine 없이는 exact하지 않음.

Read(query,state):
  inventory match는 exact pattern read.
  open slot의 current semantic filler와 과거 occurrence value를 고르는 inverse route는 별도 문제.

Credit:
  boundary reward, PLM association, POS, corrected parallel target은 존재.
  passive raw next-bit만으로 function ownership을 분리한 credit은 없음.

LegalOutput:
  construction result를 GLIM-C에서 합법화 가능.
  이는 function/route birth가 아니라 compiler 역할.
```

## 근본·형식·공학 카드

```text
근본 구조:
  construction form을 canonical GLIM bit pattern과 legal slot program으로 보존할 수 있다.
  조사·어미·활용 construction만 남으면 기존 local morphology rail이다.

형식 계약:
  form match, function identity, occurrence value, inverse query를 분리해야 한다.
  form이 같다는 사실만으로 function/value row가 유일하다고 두지 않는다.

공학 경로:
  작은 inventory가 반복 chunk를 대체하면 law+exception 장부를 줄일 수 있다.
  그러나 candidate mining, slot labels, postings, overlap resolution 비용을 모두 세야 한다.

generic 부분:
  chunking, grammar induction, construction inventory, slot matching, predictive quotient.

GLIM 고유분:
  canonical proper-part가 unseen form의 construction slot을 TOKEN/SHUFFLE보다 싸게 재사용하는 부분.
  현재 검증 양성은 local morphology/OOV에 한정된다.

미확인:
  raw GLIM만으로 고질량 natural nonlocal construction function과 instance route를 동시에 유도하는 법.
```

## 판정

```text
맞음:
  form-law / slot-value / exception ledger의 분리는 좋은 설계 원리다.
  construction은 인간 언어학적으로 learner+ledger 역할분리를 설명하는 유효한 틀이다.

틀림:
  sequence chunk를 찾으면 그 function/meaning도 자동으로 생긴다.
  CxGLearner·CxGGEC 성공을 비벡터 raw-text semantic route 증거로 계산한다.

미확인:
  외부 boundary·POS·PLM·parallel target 없이 construction function을 식별하는 natural raw cue.
```

따라서 construction grammar code·CPU·GPU를 열지 않는다. 다음 감사는 같은 form mining을 반복하지 않고,
**문서·화자·시점 등 관측 가능한 환경 변화가 별도 의미 label 없이 이산 relation law를 식별하고,
occurrence-level Write/Read route까지 줄 수 있는지**로 이동한다. 환경이 latent type만 식별하면 Cycle236
반복으로 즉시 닫는다.

## 1차 출처

- Jon-And & Michaud, *Usage-based Grammar Induction from Minimal Cognitive Principles*, Computational
  Linguistics 2024: https://direct.mit.edu/coli/article/50/4/1375/123787/Usage-based-Grammar-Induction-from-Minimal
- Xu et al., *Enhancing Language Models with Constructional Information*, ACL 2024:
  https://aclanthology.org/2024.acl-long.542/
- Cao et al., *CxGGEC: Construction-Guided Grammatical Error Correction*, ACL 2025:
  https://aclanthology.org/2025.acl-long.307/

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE15_PROGRAM_SEARCH_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE20_ANTI_UNIFICATION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE44_ADAPTOR_GRAMMAR_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE111_LOCAL_RELATION_BIRTH_RULE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE227_NATURAL_CONTENT_IDENTITY_WITNESS_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE246_VERIFIED_POSITIVE_TRICHOTOMY_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE252_SCRIPT_ROUTE_MEDIATION_NONIDENTIFIABILITY_2026-08-30.md`
