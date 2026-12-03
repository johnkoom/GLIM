# GLIM4-P 연속탐색 Cycle 169 — raw 문법귀납의 law fit과 algebra birth 분리

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__RAW_GRAMMAR_INDUCTION_FITS_RULES_INSIDE_A_SUPPLIED_TYPED_ALGEBRA_AND_VECTOR_BODY`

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
  GLIM 문자-비트와 합법 실행·조립이 embedding 전처리로 소실되지 않은 채
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 predictor를 찾는다.

반드시 지킬 것:
  성공원리인 증거보존, 주소-내용 분리, 선택 Read, reachable credit, joint legal output을 보존하고
  문법 prior·category inventory·parameter·parse chart·search까지 총비용으로 센다.

하면 안 되는 것:
  raw text 입력이라는 사실을 primitive·composition·query semantics까지 raw에서 발명했다는 뜻으로
  확대하거나, 문법귀납의 dense embedding을 무벡터 상태로 바꿔 부르지 않는다.

이번에 허가된 범위:
  새 문법귀납 문헌과 식별가능성의 이론감사만 한다. 코드·CPU 학습·GPU는 열지 않는다.
```

## 직전 자연후보의 중복 차단

한국어 주체높임 `-(으)시-`는 새 자연 `LawBirth` 후보가 아니다. Cycle86이 이미 다음과 같이 닫았다.

```text
비국소성: 있음
GLIM proper-part necessity: 없음
이유: -시- 문자열은 TOKEN도 식별하고, 인간성·사회관계·화용적 근접성은 자모에서 복구되지 않음
판정: NONLOCAL_BUT_NOT_GLIM_OWNED
```

따라서 높임 marker·support·거리·접사 폭 실험은 반복하지 않았다.

## 새 질문

Cycle168은 replay가 supplied Transformer/VAE generator를 훈련할 뿐 `LawBirth`가 아니라고 닫았다.
이번에는 raw text에서 명시적 문법범주를 귀납하는 최근 모델이 실제로 다음 전체를 발명하는지 분리한다.

```text
LawBirth(D)
  = AlgebraBirth(D) + LawFit(D | Algebra)

AlgebraBirth:
  primitive carrier, typed composition operator, address/value semantics, inverse query를 정함

LawFit:
  이미 정해진 algebra 안에서 category/rule/weight를 자료에 맞춤
```

## 2024 categorial grammar inducer의 실제 양성

Clark와 Schuler의 LREC-COLING 2024 모델은 POS annotation과 방향 bias 없이 English child-directed
raw word sequence에서 categorial grammar를 귀납했다. 20회 평균 recall-homogeneity는 `0.31 -> 0.48`,
unlabeled F1은 `0.48 -> 0.65`로 개선됐다.

이것은 다음 제한된 양성이다.

```text
fixed typed grammar 안의 latent category assignment와 parse rule probability는
명시 POS label 없이 raw sequence likelihood로 학습될 수 있다.
```

출처: https://aclanthology.org/2024.lrec-main.258.pdf

## 하지만 algebra는 태어나지 않았다

논문이 먼저 공급하는 구조는 다음이다.

```text
primitive categories
type constructors: /, \
composition: forward function application, backward function application
binary Chomsky-normal-form parse
terminal/nonterminal expansion topology
```

새 stochastic process도 arbitrary operator를 자료에서 발명하지 않는다. 사람이 정한 `p`, `q`, threshold와
위 category grammar로 가능한 category 집합을 고른다. 실제 승자 집합은 category 2,445개, primitive
638개였고, complex category에 참여한 primitive는 0~41이었다. 정수 primitive의 이름은 latent label이지
entity·event·relation의 실행 의미가 아니다.

즉 학습된 것은

```text
theta* = argmax_theta P(raw sentences | fixed AB-grammar algebra, category set)
```

이지

```text
raw GLIM events -> new address/value/query algebra
```

가 아니다.

## vector·table·목표 회계

모델은 category one-hot `delta_c`를 dense embedding matrix `E`로 사영하고 residual network로
terminal/nonterminal 확률을 계산한다. lexical emission은 전체 word vocabulary softmax이며, 모든 possible
parse tree를 marginalize한다. 따라서 `raw input`, `latent category`, `explicit grammar`라는 세 표현은 맞지만
무벡터·무장부 predictor라는 뜻은 아니다.

평가도 syntactic constituent F1/RH이다. 논문은 transparent syntax-semantics interface의 가능성을 말하지만
raw text에서 semantic denotation, relation value, inverse query를 귀납해 평가하지 않았다.

정직한 총계는 다음이다.

```text
L_total
  = L(supplied typed algebra)
  + L(selected category inventory)
  + L(dense embeddings/residual parameters)
  + L(lexical vocabulary distribution)
  + parse-chart marginalization compute
  + data residual
```

category 수·depth·prior만 GLIM terminal에 맞춰 조정하면 Cycle32/44의 PCFG·adaptor-grammar·parse-forest
계열과 같은 상태 불변량이다.

## Gold 경계가 말하는 정확한 범위

Gold(1967)는 positive text만으로는 모든 finite language와 적어도 하나의 infinite language를 포함하는
넓은 class를 exact identification-in-the-limit할 수 없고, regular language 전체조차 text presentation에서
식별 가능하지 않음을 보였다.

출처: https://langev.com/pdf/gold67limit.pdf

이 정리는 자연어 next-token BPC 근사를 불가능하다고 말하지 않는다. 다만 다음 확대를 닫는다.

```text
raw positive sequence + 무제한 hypothesis class
  -> 아무 prior·restriction 없이 유일한 grammar/algebra가 자동으로 출생
```

따라서 학습 가능한 `LawBirth`에는 제한 hypothesis class, negative/interactive evidence, causal intervention,
또는 다른 inductive bias 중 하나가 필요하다. 그 prior의 명세비용과 GLIM ownership을 숨기면 안 된다.

## 성공원리 귀납과 이번 결과

```text
성공 사례와 대조군:
  stochastic category selection 대 fixed depth/category set

실제로 좋아진 축:
  supplied AB-grammar 안의 raw syntactic category/parse induction 안정성

증거가 지지하는 원인:
  simple category와 low-index primitive reuse를 선호하는 category-set prior

GLIM 고유분과 generic 이득의 구분:
  GLIM proper-part·legal execution은 사용하지 않았고 양성은 generic grammar induction

확대하면 안 되는 주장:
  semantics, arbitrary relation birth, nonvector memory, general next-token superiority

다음 가설에 보존할 불변량:
  rule fitting뿐 아니라 algebra prior 자체의 provenance와 비용을 기록
```

Cycle168의 `shared law + unpredictable residual`은 여전히 유효하다. 이번 결과는 그 shared law도
다음 두 층으로 다시 나눠야 함을 보인다.

```text
shared law = supplied/learned algebra + fitted rules/parameters
```

## 여섯 메커니즘·근본·형식·공학 판정

```text
State:
  dense category embeddings, grammar-rule probabilities, parse chart다.

Write(address,value):
  word/category emission과 parse rule을 fit하지만 semantic address와 relation value가 분리돼 태어나지 않는다.

Compose(S_A,S_B):
  supplied /, \ function application과 binary parse로 합친다. algebra는 학습 산출물이 아니다.

Read(query,state):
  sentence likelihood의 parse marginalization이지 current query가 named relation value를 선택하는 Read가 아니다.

Credit:
  raw sentence likelihood가 category/rule parameters에 도달한다. 이는 실제 양성이다.

LegalOutput:
  word vocabulary softmax/grammar probability이며 GLIM prefix-free legal syllable joint는 제공하지 않는다.

근본 구조:
  GLIM bit를 terminal로 바꿔도 vector embedding 전단 입력이 되며 legal execution이 semantic law를 낳지 않는다.

형식:
  supplied typed composition은 명확하지만 `S(A++B)=Compose(S(A),S(B))`인 bounded predictive summary가 아니라
  parse forest/chart를 유지한다.

공학:
  2,445 category와 chart marginalization은 Transformer 대체의 저장·속도 이득 근거가 없다.

generic 부분:
  categorial grammar prior, dense category model, lexical emission, parsing algorithm.

GLIM 고유분:
  없음. TRUE/SHUFFLE/TOKEN 대조도 없다.
```

## 실패사 환원

```text
새 핵심 연산:
  stochastic category-set prior 안의 raw likelihood grammar fitting

가장 가까운 과거 계열:
  Cycle32 parse forest, Cycle44 adaptor grammar, Cycle101 supplied PCFG/program substrate,
  Cycle103 inductive-bias identifiability

같은 상태 불변량:
  supplied composition algebra + latent labels/weights + parse chart

실패 원인:
  law parameter를 fit하지만 semantic carrier와 query algebra를 raw GLIM에서 만들지 않음

비동형 차이:
  POS와 ad-hoc directional bias 없이 raw category induction이 개선된 새 외부 양성

코드 전 반례:
  category label을 permutation하거나 GLIM terminal을 TOKEN compiler로 치환해도 grammar semantics와 계산이 유지됨
```

새 양성은 기존 폐쇄를 바꾸지 않으므로 실험 후보가 아니다.

## 판정과 다음 비동형 조건

```text
맞음:
  raw sequence likelihood만으로도 supplied typed grammar 안의 latent category/rule은 유의미하게 fit될 수 있다.
  GLIM의 합법 조립대수와 corpus law learner를 분리하는 방향은 형식적으로 타당하다.

틀림:
  raw grammar induction이 primitive·composition·semantic query까지 무전제로 발명한다는 주장.
  explicit symbolic parse를 쓴다는 이유로 내부 vector와 growing chart가 사라진다는 주장.

미확인:
  GLIM proper-part와 next-loss가 semantic address/value/query algebra의 제한 class를 직접 만들고,
  그 prior를 포함한 total MDL에서 controls보다 짧고 강한지.

판정:
  NO_NEW_HYPOTHESIS__RAW_GRAMMAR_INDUCTION_FITS_RULES_INSIDE_A_SUPPLIED_TYPED_ALGEBRA_AND_VECTOR_BODY
```

다음 후보는 단순 `LawBirth`가 아니라 아래 두 식을 분리해 내야 한다.

```text
AlgebraBirth(raw GLIM proper-parts, predictive interventions)
  -> {typed carrier, Compose, address/value split, inverse-query semantics}

LawFit(events | born algebra, next-loss)
  -> reusable laws + explicitly counted residuals
```

필수 관문은 다음이다.

```text
L(algebra prior) + L(laws | algebra) + L(exceptions) + L(state/index) + search/compute
  < matched TOKEN/SHUFFLE total description and measured cost

natural nonlocal mass >= 5%
TRUE - best(SHUFFLE,TOKEN) >= 0.03 BPC
bounded Compose + selective Read + joint LegalOutput
```

이 `AlgebraBirth` 식 없이 category 수·grammar depth·parser·prior·embedding을 바꾸는 코드·CPU·GPU는 닫는다.
