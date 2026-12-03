# GLIM4-P 연속탐색 Cycle 175 — forward 후보점수와 inverse 관계읽기의 비대칭

작성일: 2026-08-30  
상태: `NO_NEW_HYPOTHESIS`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM bit와 legal execution이 전처리 장식이 아니라 동적 relation State의
  Write/Compose/Read/Credit에 직접 남는 일반 predictor를 만든다.

현재 병목:
  canonical GLIM의 확인된 양성은 local LegalOutput·rare/OOV sharing에 집중됐고,
  unknown past value를 current query로 찾아내는 nonlocal inverse Read가 없다.

이번 직접 메커니즘:
  가장 강한 GLIM-owned MTT 성공원리를 relation memory로 옮길 수 있는지
  forward candidate scoring과 inverse retrieval의 정보흐름을 분리해 판정한다.

직접 측정값:
  MTT TRUE-TOKEN/SHUFFLE ownership, body transfer의 matched ownership,
  query 이전 후보열거 필요성, state growth와 Read cost.

범위 보존:
  output 부스터의 활용처를 찾는 것이 아니라 성공원리가 GOAL 병목을 실제로 바꾸는지만 본다.
```

## 확인된 성공원리 — MTT는 실제 GLIM 양성이다

GLIM3-678 MTT는 train frequency로 정한 95% exact head를 보존하고, 5% tail만 초·중·종
conditional multiplicative factor로 점수화했다.

```text
33만 parameter, 40M, 3 seeds:
  utility                 +0.10274 BPC
  TRUE - additive         +0.02566 BPC
  TRUE - TOKEN            +0.02890 BPC
  TRUE - SHUFFLE          +0.03574 BPC

80만 parameter, 40M, 1 seed:
  utility                 +0.03553 BPC
  TRUE - TOKEN            +0.03784 BPC
  TRUE - SHUFFLE          +0.04322 BPC
```

679는 utility 유지 gate에는 실패했지만 canonical ownership 자체는 `>=0.03 BPC`로 살아 있었다.
따라서 MTT의 GLIM 고유분을 무효라고 하면 틀리다.

성공원인은 다음 네 항이다.

1. 예측할 모든 출력후보 `y`가 softmax에서 이미 열거된다.
2. 각 후보의 `phi(y)=(C,J,T)`는 후보와 함께 공짜로 주어진다.
3. base의 lexical odds와 95% head를 보존하고 uncertain tail 질량만 재배분한다.
4. 독립 factor가 아니라 `C -> J | C -> T | C,J` multiplicative chain으로 내부 의존을 보존한다.

즉 MTT는 **알려진 후보의 구조를 이용한 forward score sharing**이다.

## 핵심 정리 — forward feature와 inverse address는 다르다

출력에서는 후보 `y`가 주어졌으므로 다음을 모든 후보에 계산할 수 있다.

```text
score(y | h) = base(y | h) + F(h, phi(y))
```

관계기억에서는 current query `q`가 과거의 미지 value `v`를 먼저 찾아야 한다.

```text
v = Read(q, {(a_i,v_i)})
```

`phi(v)`는 `v`를 찾은 뒤에야 알 수 있으므로 그 자체로 `v`를 찾는 inverse address가 될 수 없다.
MTT가 제공하는 `F(h,phi(v))`를 Read에 쓰려면 다음 넷 중 하나가 먼저 필요하다.

```text
1. 모든 v_i 열거       -> relation ledger scan / attention형 비용
2. q -> row exact index -> address-value ledger
3. partial GLIM key     -> collision resolver와 exception ledger
4. learned q -> address -> generic latent/vector selector 또는 supplied schema
```

따라서 forward candidate factorization을 그대로 relation Read라고 부를 수 없다.

## 가장 강한 이식 후보의 6개 기구

`MTT-factorized relation store`를 최선형으로 적으면 다음과 같다.

```text
State:       relation rows (address, raw GLIM value)와 C/J/T factor law
Write:       현재 event에서 address와 value를 분리 저장
Compose:     row union + factor sufficient statistics 합
Read:        current query가 row를 찾은 뒤 value 후보를 MTT로 score
Credit:      retrieved row와 next legal choice의 NLL로 factor/update 수정
LegalOutput: 95% exact head + 5% joint GLIM tail normalize
```

여기서 `Read`의 “row를 찾은 뒤”가 순환정의다. row를 전부 보존하면 ledger, 보존하지 않으면
unknown relation을 찾을 정보가 없다. MTT는 value decoder를 줄일 수 있지만 address/query birth를
제공하지 않는다.

## 실제 body-transfer 대조

동일 성공원리를 input/state/operator 쪽으로 옮긴 저장 결과는 다음과 같다.

| 계열 | 실제 결과 | 귀속 판정 |
|---|---:|---|
| 687 GTPR | TRUE가 SHUFFLE/TOKEN에 `-0.01655/-0.02026` | body operator 실패 |
| 689 TRDG | relation-code TRUE-SHUFFLE `+0.07402` | global/within-event와 previous-state 미분리 |
| 후속 canonical relation lane | TRUE-SHUFFLE `+0.002122 choice-BPC` | nonlocal state 소유권 미달 |
| 693 TRSL | TRUE-SHUFFLE `+0.01781`; TF보다 `4.09x` 느림 | generic temporal bank가 큰 이득 소유 |
| 694 LR-TRSL | TRUE-SHUFFLE `+0.00666`; TF보다 `3.84x` 느림 | canonical 몫 작음 |
| 695 CPTRM | TRUE-SHUFFLE `+0.00603`; token embedding 입력 | generic memory |
| 696 GBSR | TOKEN/SHUFFLE이 TRUE보다 우수 | raw GLIM 관통도 소유권 없음 |
| 700 KPS | TOKEN-TRUE `+0.01634` | generic recurrence |
| 701 TAPES | TOKEN-TRUE `+0.00535` | learned primitive도 canonical 열세 |

따라서 MTT의 성공원리를 무시한 것이 아니라, 성공의 필요조건인 **후보 선열거**가 사라지는 순간
GLIM structural factor가 inverse relation Read를 만들지 못한다는 것이 실측과 일치한다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  MTT는 canonical C/J/T와 joint legal output을 실제로 사용한다.
  relation store에서는 raw value lineage를 보존할 수 있으나 query address는 생기지 않는다.

형식 계약:
  후보열거형 LegalOutput은 normalized joint score로 닫힌다.
  inverse Read는 query가 후보열거 전에 같은 address를 계산해야 하며 MTT에는 그 함수가 없다.

공학 경로:
  output tail factorization은 parameter sharing 가능성이 확인됐다.
  relation row scan을 붙이면 state/read cost가 관계 수에 따라 증가하고 GPU 불규칙 접근이 생긴다.

generic 부분:
  context body, row retrieval, temporal recurrence, query selector.

GLIM 고유분:
  known output candidate의 triadic tail score와 legal normalization.

미확인 주장:
  current raw context가 unknown stored relation과 동일한 canonical address를 후보열거 없이 계산한다.
```

## 판정

```text
맞음:
  MTT는 matched controls에서 확인된 GLIM 고유 output 성공이다.
  그 multiplicative conditional 원리는 future LegalOutput에 보존할 가치가 있다.

틀림:
  output candidate의 phi(y)를 읽는 것과 unknown past value를 inverse-query하는 것이 같은 문제다.
  MTT factor를 relation state에 붙이면 address/query birth도 해결된다.

미확인:
  raw current GLIM program과 past occurrence가 후보열거 없이 같은 learned address를 생성하는 자연법칙.
```

최종 판정은

`NO_NEW_HYPOTHESIS__MTT_IS_A_REAL_FORWARD_LEGALOUTPUT_SUCCESS_BUT_DOES_NOT_CREATE_QUERY_FIRST_INVERSE_RELATION_ADDRESS`

이다. MTT를 부정하지 않고 `LegalOutput` 성공원리로 보존한다. relation-memory 수리판의
code/CPU/GPU는 열지 않는다.

## 다음 비동형 조건

다음 후보에는 value 후보를 펼치기 전에 current raw GLIM context만으로 address `a_q`를 만들고,
past Write가 만든 `a_w`와 자연 relation에서 일치하는 **query-side address generation law**가 필요하다.

```text
a_w = AddrWrite(raw past GLIM event)
a_q = AddrQuery(raw current GLIM context)
relation holds => a_w = a_q
```

이 law가 supplied morphology/parser/equality가 아니고, natural nonlocal mass `>=5%`, 같은 address budget의
TRUE가 SHUFFLE/TOKEN보다 held-out `>=0.03 BPC`, row enumeration 없는 sublinear Read를 먼저 보여야 한다.

