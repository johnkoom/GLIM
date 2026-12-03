# GLIM4-P 연속탐색 Cycle 101 — raw symbol abstraction의 공급원 삼분기

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `NO_DIRECT_RAW_SYMBOLIC_GROUNDING__NEURAL_OR_SCHEMA_OR_PROGRAM_SEARCH`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

RAPI의 `E_p,D_p`를 raw GLIM stream에서 벡터·외부 형태분석·사람이 준 술어 없이 직접
발명했다는 구성적 선례가 있는가?

## 직접 감사

### 1. NSIL — raw data지만 추상화기는 neural

NSIL은 문제를 `g:X->Z` perception과 `h:Z*->Y` symbolic reasoning으로 분리한다. 그러나
raw image에서 latent concept를 만드는 `g`는 일반 neural network다. 더구나 latent concept의
가능한 값 공간 `Z`, domain knowledge `B`, symbolic search-space relation은 입력으로 주어진다.

따라서 ASP rule은 학습하지만 raw-to-symbol address birth는 벡터 인식기와 공급된 ontology가
부담한다. RAPI의 빈 `Write`를 채우는 무벡터 근거가 아니다.

### 2. Unsupervised Learning by Program Synthesis — symbolic이지만 문법과 의미론이 supplied

Ellis 등은 noisy observation을 생성하는 program과 입력을 MDL로 공동 추론해 시각 개념과
영어 굴절규칙을 복원했다. 하지만 hypothesis space는 사람이 준 PCFG sketch이며 각 production의
denotation도 SMT primitive로 정의된다. 형태 실험은 raw corpus가 아니라
`<lexeme, tense, word>` triple, phoneme sequence, supplied word-operation grammar를 받는다.

논문 자체도 domain-general synthesis는 비현실적이라고 명시하고 domain-specific grammar를
핵심 inductive bias로 둔다. 이는 Cycle15/프로그램 탐색 계열의 양성이지 raw predicate birth가 아니다.

### 3. Machines That Invent Logic — primitive label은 없지만 executable substrate가 supplied

공개된 2026 manuscript는 zero/succ/eq/add/sub/mod처럼 arity와 실행동작이 이미 정해진 black-box
primitive를 조합·열거하고, finite test-set의 behavioral equivalence와 MDL로 program을 묶는다.
typed universe, executable I/O, target behavior가 있어야 abstraction이 태어난다. 자연 raw text의
문자열만으로 primitive semantics와 intervention set까지 발명한 결과가 아니다. peer review와 독립
재현도 확인되지 않았다.

## 공급원 삼분기

현재 확인된 raw-to-symbol abstraction의 실제 공급원은 다음 셋이다.

```text
raw perceptual input -> learned neural metric/encoder -> latent symbol
structured input     -> supplied ontology/grammar/primitive semantics -> symbolic induction
raw-ish observation  -> supplied DSL 안의 program enumeration + MDL -> symbolic program
```

GLIM 조건에서 첫째는 vector, 둘째는 외부 schema, 셋째는 이미 봉인된 program-search이며
세 경로 모두 `raw GLIM proper-part 자체가 E_p,D_p를 발명`하는 직접증거가 아니다.

## RAPI 메커니즘 판정

| 요구 | 문헌이 제공한 것 | GLIM-P 판정 |
|---|---|---|
| State | latent concept/program/rule | 공급원 의존 |
| Write | neural classification 또는 supplied DSL search | 실패 |
| Compose | ASP/program composition | 구조 양성 |
| Read | supplied label/task output | natural next-choice query 아님 |
| Credit | label loss/MDL | 사용 가능하나 generic |
| LegalOutput | task-specific target | GLIM-C 별도 필요 |
| 비동형성 | symbolic program은 가능 | grounding에서 vector/schema/search 환원 |
| 자연 GLIM 소유권 | matched TRUE/SHUFFLE/TOKEN 없음 | 미확인 |

## 판정

이 문헌군은 Cycle100의 `abstraction -> induction -> retrieval` topology를 다시 지지한다. 그러나
가장 앞의 abstraction source는 해결하지 않는다.

```text
맞음:
  RAPI가 겨냥한 병목은 최신 neuro-symbolic/program-synthesis 연구에서도 실제 병목이다.
  symbolic composition 자체는 neural vector 없이 가능하다.

틀림:
  raw data를 썼다는 말이 raw-to-symbol grounding까지 symbolic이라는 뜻이다.
  unlabeled primitive가 supplied primitive semantics도 없다는 뜻이다.

미확인:
  natural raw GLIM bit만으로 벡터·schema·program enumeration 없이 E_p,D_p를 발명할 수 있다.
```

최종 상태는
`NO_DIRECT_RAW_SYMBOLIC_GROUNDING__NEURAL_OR_SCHEMA_OR_PROGRAM_SEARCH`.

코드·학습·GPU는 열지 않는다. 다음 이론감사는 이 삼분기가 단순 문헌 경향인지, 관측 raw
sequence만의 abstraction 공급원에 대한 형식적 환원인지 증명한다.

## 1차 문헌

- Cunnington et al., `Neuro-Symbolic Learning of Answer Set Programs from Raw Data`, IJCAI 2023:
  https://www.ijcai.org/proceedings/2023/399
- Ellis, Solar-Lezama, Tenenbaum, `Unsupervised Learning by Program Synthesis`, NIPS 2015:
  https://papers.neurips.cc/paper/5785-unsupervised-learning-by-program-synthesis.pdf
- Moyo, `Machines That Invent Logic: Self-Discovering Symbolic Abstractions from Unlabeled Primitives`,
  public manuscript, 2026:
  https://www.researchgate.net/publication/400052358_Machines_That_Invent_Logic_Self-Discovering_Symbolic_Abstractions_from_Unlabeled_Primitives
