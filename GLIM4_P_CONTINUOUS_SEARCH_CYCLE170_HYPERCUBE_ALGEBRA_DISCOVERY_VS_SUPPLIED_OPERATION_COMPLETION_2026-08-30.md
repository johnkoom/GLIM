# GLIM4-P 연속탐색 Cycle 170 — HyperCube algebra discovery와 supplied operation completion 분리

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__HYPERCUBE_COMPLETES_A_SUPPLIED_BINARY_TABLE_WITH_GROUP_MATRIX_PRIOR_NOT_RAW_RELATION_ALGEBRA_BIRTH`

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
  raw GLIM 문자-비트가 계속 실제 피연산자로 남으면서 동적 의미관계를 학습·보존·선택 읽는
  GLIM 고유 일반 predictor를 찾는다.

반드시 지킬 것:
  강한 외부 성공의 이름이 아니라 성공 원인, 공급된 정보, 총 parameter/state/compute를 분리한다.

하면 안 되는 것:
  Cayley-table completion을 raw language relation birth로 확대하거나,
  unitary matrix/tensor를 무벡터 GLIM 상태로 바꿔 부르거나,
  이미 닫힌 GLIM edit groupoid·finite monoid를 다시 실험하지 않는다.

이번에 허가된 범위:
  HyperCube 원문의 수학·입력계약·공학비용과 GLIM 환원만 감사한다.
```

## 조사 이유

Cycle169는 `LawBirth = AlgebraBirth + LawFit`으로 분리했다. ICLR 2025 HyperCube는 논문 제목과 결론에서
`group structure discovery`를 직접 주장하며 Transformer보다 압도적인 sample/step efficiency를 보였다.
따라서 실제로 raw observations에서 primitive와 composition algebra가 태어나는지 확인할 가치가 있다.

출처: https://proceedings.iclr.cc/paper_files/paper/2025/file/09d320a5b92d74bbde3d0c4f52e680a9-Paper-Conference.pdf

## 외부 성공의 정확한 크기와 원인

Binary Operation Completion(BOC)에서 finite set `S`, binary operation의 일부 정답 triple
`(a,b,c)`가 주어진다.

```text
a o b = c
```

HyperCube는 operation tensor `D[a,b,c]`의 관측 entry를 학습하고 미관측 entry를 완성한다. group 또는
group-like task에서 full HyperCube는 약 18%의 table, shared-embedding 판은 약 5%의 table로 perfect test
accuracy에 도달했다. Transformer보다 대부분 100배, shared 판까지 합치면 최대 1000배 적은 training step이
보고됐다.

성공 원인은 단순 큰 tensor가 아니다.

```text
T[a,b,c] = Tr(A_a B_b C_c) / n
```

matrix multiplication의 associativity를 architecture에 넣고, regularizer가 factor slice를 unitary
representation으로 몰아 group-homomorphism에 맞는 해를 우선한다. 실제 group operation과 inductive bias가
일치하면 적은 관측으로 나머지 table을 복원한다. non-group/high-order operation에서는 더 많은 data가 필요했다.

이는 GLIM 성공원리로 다음 하나를 강하게 지지한다.

> 실제 데이터 생성법칙과 맞는 composition algebra prior는 generic Transformer보다 표본·학습단계를
> 자릿수로 줄일 수 있다.

## 그러나 AlgebraBirth가 아닌 이유

입력에서 이미 다음을 공급한다.

```text
element set S와 각 element identity
binary arity
closed output alphabet S
observed operands a,b와 result c의 정렬된 triples
한 operation의 partial Cayley table이라는 task boundary
```

모델도 다음 prior를 공급한다.

```text
composition = matrix multiplication
target class = finite group/group-like operation
desired structure = associativity + unitary representation
```

즉 발견하는 것은 `어떤 raw span이 entity인지`, `어떤 두 occurrence가 operand인지`, `result가 무엇인지`,
`어떤 query가 어느 relation을 읽어야 하는지`가 아니다. 이미 완전히 주소화된 partial binary map의 빈칸을
맞는 group prior로 채운다.

```text
HyperCube:
  supplied (a,b,c) triples + supplied group-representation bias
  -> missing c for supplied (a,b)

GLIM-P가 요구하는 것:
  raw bitstream + next-loss
  -> operands, operation boundary, address/value, query semantics, reusable law
```

두 문제 사이에 바로 active GOAL의 `address/content/query birth`가 남아 있다.

## vector·storage·compute 회계

논문은 symbol을 one-hot vector로 linearize하고 `A,B,C in C^(n x n x n)`의 matrix-embedding dictionary를
학습한다. full architecture의 parameter/memory/compute는 `O(n^3)`이며, 논문도 scalability 한계로 명시한다.
band-diagonal 판은 `O(n^2)`로 줄지만 여전히 finite element inventory별 learned matrix slice다.

따라서 다음 중 어느 주장도 성립하지 않는다.

```text
무벡터/무행렬 algebra learner
corpus-growing relation content 없는 predictor
raw GLIM proper-part에서 직접 태어난 operator
general natural-language next prediction 우위
```

## GLIM 이식 환원

가장 가까운 이식은 GLIM program 또는 relation을 element로 두고 다음을 학습하는 것이다.

```text
GLIM element a o GLIM element b -> GLIM element c
```

하지만 세 갈래 모두 닫혀 있다.

1. `o = 문자열/프로그램 이어붙이기`
   - canonical GLIM은 이미 associative prefix monoid지만 이것은 orthographic composition이다.
   - Cycle18의 syntactic congruence monoid와 Cycle52의 injective monoid/Hankel rank 불변으로 환원된다.

2. `o = 초·중·종 edit/groupoid`
   - `g_t ... g_(t-k+1) = p_t p_(t-k)^(-1)`로 endpoint relation에 망원경 소거되거나
     중간을 전부 보존하는 lossless stream이 된다.
   - `GLIM_707_713_근본종합`에서 무실행 폐쇄됐다.

3. `o = corpus semantic relation`
   - operand/result triple을 먼저 추출하면 parser·ontology·relation ledger를 공급한 것이다.
   - 추출하지 않으면 HyperCube loss의 `D[a,b,c]` 자체를 만들 수 없다.

group operation은 closure·associativity·identity·inverse를 요구한다. 자연 담화의 entity-role-event update는
대체로 partial, noninvertible, context-dependent이며 한 closed Cayley table이라는 자연증거가 없다.

## 여섯 메커니즘·근본·형식·공학 판정

```text
State:
  element별 learned matrix slices A_a, B_b, C_c와 completed operation tensor다.

Write(address,value):
  supplied address (a,b)에 supplied value c를 loss로 쓴다. raw address/value birth는 없다.

Compose(S_A,S_B):
  matrix multiplication은 exact associative하고 성공원인의 핵심이다. 그러나 vector/matrix prior다.

Read(query,state):
  supplied pair (a,b) query로 c 전체를 score한다. 자연 current context에서 query가 태어나지 않는다.

Credit:
  observed table entries의 differentiable loss와 unitarity regularizer다. triple alignment가 supplied다.

LegalOutput:
  finite S의 operation result softmax/score이며 GLIM legal syllable joint가 아니다.

근본 구조:
  GLIM legal composition을 쓰면 orthographic monoid이고 semantic group law가 되지 않는다.

형식:
  group task의 Compose는 강하지만 general language relation의 partial/noninvertible update를 표현하는 계약이 없다.

공학:
  aligned BOC에서는 step/sample 효율이 매우 강한 양성이다. general inventory는 full O(n^3), band O(n^2)다.

generic 부분:
  group representation, tensor completion, gradient descent.

GLIM 고유분:
  없음. raw GLIM·TRUE/SHUFFLE/TOKEN이 사용되지 않았다.
```

## 성공원리 귀납

```text
관측된 성공:
  group-aligned task에서 partial table completion이 Transformer보다 훨씬 적은 data/step으로 일반화

지지된 원인:
  associativity와 unitary group representation을 계산그래프·regularizer에 직접 넣은 matched algebra prior

아직 없는 능력:
  raw natural GLIM stream에서 operand/result/query와 맞는 algebra class를 스스로 식별

새 메커니즘 후보:
  없음. GLIM edit/concatenation group화를 하면 과거 폐쇄와 동형

고유 예측:
  실제 natural relation이 supplied algebra와 맞을 때만 자릿수 sample efficiency가 가능

반증:
  non-group operation 또는 address triple 미공급에서 이득이 사라짐
```

## 판정과 다음 비동형 조건

```text
맞음:
  맞는 algebraic prior는 Transformer보다 표본·학습단계 효율을 자릿수로 개선할 수 있다.
  partial operation table에서 latent unitary representation과 missing operation result를 학습할 수 있다.

틀림:
  HyperCube가 raw observation에서 relation operands와 operation semantics까지 발명했다는 주장.
  GLIM concat/edit를 group operation으로 부르면 자연 의미 대수가 된다는 주장.

미확인:
  자연 raw GLIM에서 self-grounded closed/partial operation triples가 >=5% 질량으로 존재하며,
  canonical proper-part가 controls보다 그 law를 더 짧게 식별하는지.

판정:
  NO_NEW_HYPOTHESIS__HYPERCUBE_COMPLETES_A_SUPPLIED_BINARY_TABLE_WITH_GROUP_MATRIX_PRIOR_NOT_RAW_RELATION_ALGEBRA_BIRTH
```

다음 `AlgebraBirth` 문헌·자연자료 후보는 최소 다음 차이를 보여야 한다.

```text
raw GLIM spans
  -> self-grounded operand identities and operation boundaries
  -> observed (a,b,c) triples without parser/ontology/embedding teacher
  -> learned partial/noninvertible composition law
  -> current-context inverse Read
```

그리고 `L(triple extractor) + L(algebra prior) + L(operation law) + L(exceptions/state)`를 모두 센 뒤
natural mass `>=5%`, TRUE-best control `>=0.03 BPC`, bounded Compose를 통과해야 한다. 이 식이 없는
group·Cayley·unitary·tensor 후보의 코드·CPU·GPU는 열지 않는다.
