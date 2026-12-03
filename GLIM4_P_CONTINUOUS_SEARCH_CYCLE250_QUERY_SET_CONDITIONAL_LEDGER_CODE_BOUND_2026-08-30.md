# GLIM4-P 연속탐색 Cycle 250 — 질문집합 조건부 장부 부호 하한

작성일: 2026-08-30  
판정: `NEW_NECESSARY_CONDITION__LEDGER_COMPRESSION_MUST_INCLUDE_QUERY_FUNCTION__NO_READY_CANDIDATE`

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
  GLIM 문자-비트와 합법 실행·조립이 online State/Write/Read에 남으면서
  동적 의미·문맥 관계를 학습·보존·선택 읽는 일반 predictor를 만든다.

현재 병목:
  GLIM-bit learner가 exact ledger의 관계행을 법칙으로 대체하는 비중복 구조는 맞지만,
  현재 query에서 어떤 삭제행을 재생성할지 정하는 자연 query law가 없다.

이번 직접 진전:
  learner+ledger 총비용에 answer/value뿐 아니라 query-answer function의 식별정보가
  반드시 포함됨을 조건부 부호 하한으로 고정한다.
```

## 장부의 실제 대상은 행 목록이 아니라 질문-답 함수다

관계장부 `E`와 실행 중 허용되는 질문집합 `Q`를 두고

```text
F_E(q) = Read(q,E),  q in Q
```

를 장부가 보존해야 하는 실제 함수라 하자. learner가 공유법칙 `U`와 residual `R`로 장부를 압축한다면
decoder는 모든 허용 질문에서 다음을 만족해야 한다.

```text
D(U,R,q) = F_E(q)
```

서로 다른 두 장부가 어떤 `q`에서 다른 답을 내면 `(U,R)`도 둘을 구별해야 한다. 따라서 prefix code의
Kraft 하한으로 평균 총길이는 query-answer 함수의 엔트로피보다 작을 수 없다.

```text
E[length(U,R)] >= H(F_E)

side information C가 있으면:
E[length(U,R | C)] >= H(F_E | C)
```

즉 같은 value가 반복된다는 사실만으로 address/index가 사라지지 않는다. `U`가 value를 재생성해도
어느 `q`에서 그 value를 내야 하는지 모르면 route residual이 남는다.

## GLIM 법칙의 순절감식

canonical proper-part 관측을 `G_TRUE`, matched code 관측을 `G_CTRL`, 이미 공통인 노출·빈도·경계를
`C`라 하자. 이상적 conditional code에서 GLIM이 줄일 수 있는 최대 query-answer 잔차는

```text
I(F_E ; G_TRUE | Q,C)
```

이고, control 대비 순이득은 법칙·탐색비까지 빼야 한다.

```text
Delta_net
  <= I(F_E ; G_TRUE | Q,C)
     - I(F_E ; G_CTRL | Q,C)
     - [L(U_TRUE)-L(U_CTRL)]
     - [L(Search_TRUE)-L(Search_CTRL)]
```

실제 사전등록에서는 이상적 엔트로피를 주장하지 않고 prequential code로 상계를 측정한다.

```text
[L_CTRL(U,Q,R,data) - L_TRUE(U,Q,R,data)] / heldout_char_bits >= 0.03 BPC
covered nonlocal legal-choice mass >= 5%
```

여기서 `L(Q)` 또는 query constructor 비용을 빼면 learner가 relation law가 아니라 외부 질문표를 공짜로
받은 셈이 된다.

## query-set 식별 삼분경계

raw text에서 `Q`를 어디서 얻는지에 따라 기존 계열로 정확히 갈린다.

### 1. Q가 suffix·equality·고정 window

```text
Q = exact recent bits / repeated literal / fixed episode
```

질문은 완전 관측 가능하지만 결과는 LCC, CTW/PPM, Infini-gram, gapped n-gram 장부다. 동적 의미관계가
아니라 동일 표면문맥의 successor 함수다.

### 2. Q가 semantic role·entity·scope

```text
Q = subject-of / refers-to / cause-of / active-instance
```

원하는 relation Read는 정의되지만 parser, coreference, role label, teacher, membership query가 먼저
필요하다. 최근 register-automata 학습도 positive/negative characteristic sample을 요구하고,
one-counter 학습은 모든 prefix의 counter value까지 입력받는다. 이는 raw next-bit에서 query가 출생한
것이 아니다.

### 3. Q 자체를 next-loss로 학습

```text
raw GLIM -> candidate query predicates -> retained relation rows
```

이는 predictive quotient, graph partition, program/grammar search, RAPI/CBPD LawBirth다. query별 rule과
exception을 늘리면 장부를 query program으로 재부호화했을 뿐이고, 제한하면 자연 relation을 놓친다.
Cycle69·168·174·221·226의 실패 원인이 그대로 남는다.

## easy-to-hard composition 문헌의 정확한 경계

2025 COLT의 k-fold composition 결과는 무구조 hard sample만으로는 SQ learner가 지수 표본을 요구할 수
있지만, 같은 숨은 함수의 쉬운 합성 예제가 함께 있으면 Transformer가 다항 표본·시간으로 학습할 수 있음을
보였다. 이는 `짧은 관계에서 배운 operator를 긴 관계에 재사용`한다는 원리가 유효할 수 있음을 지지한다.

그러나 GLIM 문자 내부 C/J/T 조립은 semantic relation operator의 쉬운 예제가 아니다. 자연 text에서
short/long occurrence가 같은 operator라는 관측 가능한 표식이 없으면 curriculum identity를 외부에서
공급한 셈이다. 연결어미·allomorph 표식을 그 표식으로 쓴 AIA-RAPI/CARO는 실제 1M에서 pair와 exact
Compose를 만들었지만 nonlocal proof mass `0.6561%`, TRUE gain `-0.001561 BPC`로 봉인됐다.

따라서 curriculum이라는 이름도 query/operator identity 비용을 없애지 않는다.

## cold-start block 가설 환원

Cycle249 뒤 잠시 열린 최선형은 다음이었다.

```text
처음 나온 어형의 GLIM proper-part -> 임시 relation block
관측이 쌓임                    -> exact relation ledger가 block prior를 override
```

하지만 이는 Cycle53과 HBR-KT Cycle148의 명시적 폐쇄와 같다.

- 648/667은 unseen Hangul input prior에서 TRUE 소유권을 확인했다.
- relation block의 content/edge는 관측 전 알 수 없고 일반 적용질량도 작았다.
- known word에서 FORM을 offline block으로 compile하면 TOKEN class lookup이 exact 모사한다.
- FORM만으로 block을 매번 추론하면 static-form semantics F1이다.

따라서 cold-start block을 새 이름으로 코드화하지 않는다.

## 여섯 메커니즘 감사

```text
State:
  shared law U + explicit query constructor Q_U + residual relation ledger R + GLIM-C.

Write(address,value):
  Q_U와 같은 key를 source에서도 계산할 때만 law-covered row로 쓴다.
  그렇지 않은 row는 exact residual에 남긴다.

Compose(S_A,S_B):
  U와 Q_U가 fixed라면 residual union과 boundary replay가 가능하다.
  learned query partition의 재학습은 exact bounded Compose가 아니다.

Read(query,state):
  Q_U(raw current GLIM)가 row 후보열거 전에 key를 내야 한다.

Credit:
  next-bit prequential NLL + law bits + query constructor bits + route/index bits
  + residual/value bits + search bits.

LegalOutput:
  GLIM-C가 합법 joint distribution을 보장한다.
```

## 근본·형식·공학 카드

```text
근본 구조:
  raw GLIM proper-part가 Write와 query constructor 양쪽의 실제 입력이어야 한다.

형식 계약:
  exact Read에서는 query-answer 함수를 구별하는 conditional information을 보존해야 한다.
  approximate merge는 predictive rate-distortion으로 별도 판정한다.

공학 경로:
  U가 Q와 answer를 함께 재생성할 때만 index row와 value row를 동시에 줄인다.

generic 부분:
  prefix coding, register/automata learning, curriculum learning, graph/program search.

GLIM 고유분:
  matched controls보다 짧은 raw proper-part query-answer law의 순 prequential code.

미확인:
  자연 비국소 질량 5% 이상에서 그런 law가 존재하는가.
```

## 판정

```text
맞음:
  GLIM-bit learner가 공유법칙을 맡고 장부가 예외를 맡는 분리는 최종 설계 원칙이다.
  shared law가 query와 answer를 함께 재생성하면 장부의 index와 value를 동시에 줄일 수 있다.

틀림:
  value law만 배우면 relation address/index도 자동으로 압축된다.
  OOV form prior가 unseen relation block까지 조립한다.
  supplied semantic query나 curriculum label을 raw self-supervision으로 계산한다.

미확인:
  raw GLIM source와 current query가 독립 계산하는 고질량 nonlocal query-answer law.
```

이번 주기의 종이후보는 query 비용을 넣자 모두 기존 계열로 환원됐다. 다음 비동형 입력은 단순 새
자료구조가 아니라 아래 자연 증거여야 한다.

```text
raw source observable -> key k
raw later query       -> same key k
shared law            -> answer or sharply smaller candidate set

그리고 k의 법칙·검색·예외 총부호가 matched TOKEN/SHUFFLE보다 짧아야 한다.
```

코드·학습·CPU/GPU는 열지 않는다. 활성 탐색은 계속한다.

## 1차 출처

- Balachander et al., *Passive Learning of Regular Data Languages in Polynomial Time and Data*:
  https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.CONCUR.2024.10
- Krogmeier et al., *Scalable Learning of One-Counter Automata via State-Merging Algorithms*:
  https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.FSTTCS.2025.35
- Wang et al., *Learning Compositional Functions with Transformers from Easy-to-Hard Data*:
  https://proceedings.mlr.press/v291/wang25a.html
- Kim et al., *SCRIPT: A Subcharacter Compositional Representation Injection Module for Korean PLMs*:
  https://aclanthology.org/2026.findings-acl.104/

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE53_OPEN_WORLD_RELATION_COLD_START_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE69_UNSEEN_EDGE_NO_FREE_LUNCH_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE148_HBR_KT_TOKEN_SIMULATION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE168_CONSOLIDATION_REPLAY_VS_GENERATIVE_LAW_BIRTH_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE174_EXACT_ONLINE_ERASURE_EQUIVALENCE_AND_APPROXIMATE_RETENTION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE215_LEARNER_LEDGER_NONREDUNDANCY_GATE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE226_RECOMPUTE_OR_STORE_ROUTE_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE249_FORM_OWNERSHIP_NONLOCALITY_MASS_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CARO_1M_VERDICT_2026-08-29.md`
