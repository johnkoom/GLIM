# GLIM4-P 연속탐색 Cycle 163 — binding carrier·latent state 문헌 감사

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__ROBUST_BINDING_STILL_REQUIRES_POSITION_IDENTITY_OR_POINTER_CARRIER__RAW_GLIM_ADDRESS_BIRTH_MISSING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE
```

## 활성 GOAL 카드

- 미해결 병목: raw GLIM proper-part가 자연 관계의 address와 content를 낳고, query가 그중 하나를
  선택하며, chunk 경계에서 bounded Compose되는 새 상태 대수가 없다.
- 이번 질문: 2025–2026 binding·latent-state 문헌에 position/equality/table/vector/matrix와 비동형인
  선택 읽기 운반체가 실제로 제시됐는가?
- 성공 원인 우선: 결합에 성공한 모델이 무엇을 저장하고 어떤 식별자로 다시 찾는지 먼저 환원한다.
- 범위 잠금: 성공한 Transformer 내부기제를 이름만 바꿔 GLIM 고유 알고리즘이라 부르지 않는다.

## 새 1차 문헌의 실제 성공 원인

### 1. ICLR 2026 — positional·lexical·reflexive 혼합

`Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context`는 9개 모델·10개 binding
과제에서 다음 세 read 경로를 분리했다.

```text
positional: 관계가 있던 group position으로 찾아간다.
lexical: query의 bound counterpart identity로 해당 group을 찾는다.
reflexive: 먼저 얻은 target의 direct pointer로 원래 token을 다시 찾는다.
```

긴 목록의 중간 위치에서 positional 경로가 약해지자 lexical·reflexive 경로가 보완했고, 세 경로를
합친 causal model은 next-token distribution을 95% agreement로 근사했다. 그러나 binding 정보는 entity
token의 residual-stream vector에 쓰이고 attention으로 읽힌다. 실험 과제도 disjoint entity set, entity
group, template, query/target role을 명시해 관계 slot을 공급한다.

출처:
- https://proceedings.iclr.cc/paper_files/paper/2026/hash/2eeff35664016c7f0f8aa704f0d9a83e-Abstract-Conference.html
- https://proceedings.iclr.cc/paper_files/paper/2026/file/2eeff35664016c7f0f8aa704f0d9a83e-Paper-Conference.pdf

### 2. ICML 2025 — residual stream addressable memory

`How Do Transformers Learn Variable Binding in Symbolic Programs?`는 최대 4단계 assignment chain을
dereference하는 Transformer를 분석했다. 성공 단계에서 residual stream이 addressable memory로 작동하고
specialized attention head가 token position 사이에 정보를 routing했다. 즉 변수·값 relation의 출생은
program의 명시적 assignment 문법이 공급하고, 선택 읽기는 vector state와 position routing이 담당한다.

출처: https://proceedings.mlr.press/v267/wu25j.html

### 3. ICLR 2026 — NTP latent concept 식별성

`I Predict Therefore I Am`은 latent discrete concept로 token을 생성하는 모델을 가정하고, NTP 표현이
문맥 아래 concept posterior probability의 log를 invertible linear transform까지 근사함을 보였다.
이는 next loss가 latent factor를 표현하게 할 수 있다는 양성 원리다. 하지만 state는 concept별 posterior
coordinate이고, latent generative family를 먼저 가정하며, 결과 표현도 linear vector다. raw GLIM
proper-part에서 relation address/query law가 생기는 구성은 아니다.

출처:
https://proceedings.iclr.cc/paper_files/paper/2026/hash/db7c4a8a0c1bf8b405f21c783bbf9eae-Abstract-Conference.html

### 4. AAAI 2025 — relational NeSy Markov state

`Relational Neurosymbolic Markov Models`는 관계 논리 제약과 확률 순차모델을 결합해 relational state의
일관성과 OOD 일반화를 얻었다. 그러나 symbolic experiment는 정확한 시작 좌표·action과 NetHack의
기본 movement/damage rule을 공급하고 enemy transition만 신경망으로 채운다. 논문 자체도 자연언어 같은
subsymbolic 입력은 tensor와 neural predicate로 symbolic state에 매핑한다고 명시한다. 따라서 raw
GLIM에서 predicate·argument address를 스스로 낳는 해법이 아니다.

출처:
https://ojs.aaai.org/index.php/AAAI/article/view/33777

## 두-binding carrier 충돌 보조정리

동시에 살아 있는 두 relation을 `b1=(a1,v1)`, `b2=(a2,v2)`, query를 `q1`, `q2`라 하자. read가
`Read(S,q1)=v1`, `Read(S,q2)=v2`를 만족하고 `v1 != v2`일 수 있으려면, write 뒤 query가 참조하는
운반체 `c1`, `c2`가 그 두 relation을 구별해야 한다.

```text
c1 = c2이고 Read가 (S, carrier)만 본다면
  Read(S,c1) = Read(S,c2)
이므로 v1 != v2를 동시에 복원할 수 없다.
```

따라서 살아 있는 임의 binding마다 적어도 query가 구별 가능한 carrier가 필요하다. 관측 논문의 세
carrier는 다음과 정확히 대응한다.

```text
position index       -> 위치 테이프·token-position address
counterpart identity -> equality/posting lookup
direct pointer       -> pointer ledger
```

이 보조정리는 새 기억매체를 발명한 것이 아니라 Cycle58의 injective left-inverse 정보하한을 실제 binding
read에 적용한 2-relation corollary다. `n`개의 독립 relation과 `r`개의 가능한 value에서 exact read가
필요하면 상태의 유효정보는 여전히 최소 `n log2(r)` bit다. 여러 read 경로를 섞으면 단일 경로의 오류는
줄일 수 있지만, 각 경로가 참조할 relation identity 자체는 사라지지 않는다.

## GLIM 환원과 중복 감사

| 문헌상 기제 | GLIM 무벡터 이식 시 필요한 것 | 기존 실패군 | 판정 |
|---|---|---|---|
| positional binding | occurrence/group 위치와 content 저장 | Cycle75/76 위치·surface retrieval | 위치 장부 |
| lexical binding | counterpart별 posting과 동반 content | equality/table 계열 | identity 장부 |
| reflexive binding | target occurrence로 가는 직접 pointer | Cycle109 pointer/register | 포인터 장부 |
| residual addressable memory | token별 hidden carrier와 routing | Cycle57 vector/matrix fast memory | 일반 벡터 몸체 |
| posterior concept coordinates | concept family와 posterior state | Cycle110/112 latent/vector state | 가정된 latent vector |
| relational NeSy state | predicate·argument·rule 또는 neural predicate | Cycle81–83 supplied atom/RAPI | 관계 출생 외부공급 |

새로 얻은 성공 원리는 `robust read는 오류형이 다른 복수 carrier를 혼합한다`는 것이다. 그러나 GLIM에서
carrier 하나도 raw next loss로 출생하지 않은 상태에서 세 ledger를 섞는 것은 성공 원인의 앞부분을
건너뛴다. 따라서 이 원리는 `GENERIC_POSITIVE_PRINCIPLE_ONLY__NOT_A_CANDIDATE`다.

## 여섯 메커니즘·근본·형식·공학 판정

```text
State:
  새 문헌의 성공 state는 context token vector, posterior coordinate, 또는 supplied relational variable다.
  raw GLIM proper-part로 태어난 새 discrete state invariant는 없음.

Write:
  binding group/assignment/predicate가 이미 주어진 위치에 relation을 쓴다.
  GLIM 문자-비트 관측만으로 address와 content를 분리해 쓰는 법은 없음.

Compose:
  Transformer layer routing 또는 Markov transition은 있으나,
  두 GLIM bit chunk의 relation state를 bounded associative law로 합치는 식은 없음.

Read:
  position, counterpart equality, direct pointer의 세 선택 읽기는 실재한다.
  무벡터 이식하면 위치·posting·pointer ledger로 환원된다.

Credit:
  NTP/과제 gradient는 carrier 사용을 학습하지만 raw relation type과 query role은 과제 구조가 공급한다.
  canonical GLIM이 SHUFFLE/TOKEN보다 carrier birth를 소유한다는 직접 credit 증거는 없음.

LegalOutput:
  일반 token softmax 또는 과제별 distribution이다.
  GLIM legal execution projection과 결합된 새 relation read 법은 없음.

근본 구조:
  GLIM 문자→bit proper-part는 어느 문헌의 causal carrier도 아니다.

형식:
  두-binding collision lemma와 Cycle58 하한은 exact다.
  문헌에서 관측된 세 carrier가 가능한 모든 알고리즘의 완전분류라는 주장은 하지 않는다.

공학:
  현재 문헌 기제를 옮기면 context-growing memory와 random access가 필요하다.
  새 후보가 없으므로 CPU prototype·GPU kernel 모두 열지 않는다.
```

## 판정과 다음 비동형 조건

```text
맞음:
  최근 대형 LM의 robust binding은 position 하나가 아니라 positional·lexical·reflexive carrier를 섞는다.
  선택 read에는 동시에 살아 있는 relation을 구별하는 carrier가 필요하다.

틀림:
  세 carrier의 혼합만 무벡터화하면 GLIM 고유 비장부 알고리즘이 된다는 주장.
  NTP latent-concept 식별성이나 NeSy relation state가 raw GLIM address birth를 해결했다는 주장.

미확인:
  canonical proper-part가 matched SHUFFLE/TOKEN보다 짧은 shared law로 carrier를 낳는 자연 relation이 있는지.

판정:
  NO_NEW_HYPOTHESIS__ROBUST_BINDING_STILL_REQUIRES_POSITION_IDENTITY_OR_POINTER_CARRIER__RAW_GLIM_ADDRESS_BIRTH_MISSING
```

다음 입력은 새 memory container가 아니라 **carrier birth law**여야 한다. 후보가 되려면 한 식 안에서 다음을
모두 만족해야 한다.

1. raw GLIM occurrence만 받아 relation carrier와 content를 분리한다.
2. unseen relation instance에도 같은 shared law가 carrier를 만든다.
3. position, equality/posting, copied pointer, supplied predicate, dense vector posterior, program enumeration과
   비동형임을 두-history 반례로 보인다.
4. `Compose(S(x),S(y))=S(xy)` 또는 명시한 오차경계로 chunk 병렬화가 가능하다.
5. proper-part leaf 삭제·교환이 carrier birth와 query answer를 함께 바꾸는 causal intervention을 정의한다.
6. 자연 next-loss에서 적용질량 `>=5%`, TRUE-best(SHUFFLE,TOKEN) `>=0.03 BPC`를 사전등록할 수 있다.

이 조건을 만족하는 State/Write/Compose/Read/Credit/LegalOutput 식이 나오기 전까지 code·CPU·GPU는 닫는다.

