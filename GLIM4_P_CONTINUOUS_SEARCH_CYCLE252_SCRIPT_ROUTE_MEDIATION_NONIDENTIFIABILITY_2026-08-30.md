# GLIM4-P 연속탐색 Cycle 252 — SCRIPT 자모 양성과 route-mediation 비식별성

작성일: 2026-08-30  
판정: `NEW_EVIDENCE_BOUND__DOWNSTREAM_GAIN_DOES_NOT_IDENTIFY_PREFIX_ROUTE_MEDIATION__SCRIPT_IS_LOCAL_FORM_BIAS_PLUS_PRETRAINED_VECTOR_SEMANTICS`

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
  raw GLIM 문자-비트가 learner의 route와 ledger의 address/value에 online으로 남고,
  current prefix가 필요한 비국소 관계 행만 선택 읽게 한다.

직전 병목:
  future target은 correct row를 사후 감독할 수 있지만, prefix가 그 row를 식별하려면
  별도의 target-before route information이 필요하다.

이번 질문:
  SCRIPT의 한국어 NLU/NLG 향상이 자모가 그 route information을 제공했다는 자연 증거인가.
```

## SCRIPT에서 실제로 확인된 성공

SCRIPT는 한글의 세 구성 원리인 초성·중성·종성 조립, 공간 배열, 순서를 명시적으로 사용한다. 자모
sequence를 GRU, 합·연결, convolution, pooling으로 subword 크기의 dense representation으로 압축한다.
그 뒤 원래 pretrained subword embedding을 query, 자모 representation을 key/value로 하는
cross-attention으로 결합하고 결과를 Transformer stack에 넣는다.

논문은 자모 단독 압축 표현이 large Korean corpus에서 pretraining되지 않아 `semantic expressiveness`가
부족하다고 직접 명시하고, 이 때문에 pretrained subword embedding과 융합한다. 즉 성공한 정보분업은
다음과 같다.

```text
자모 branch:       형태·형태음운·활용의 국소 compositional bias
pretrained PLM:    lexical semantics와 문맥 선택
Transformer/body:  task-specific contextual computation
```

실험 양성도 이 해석과 일치한다.

```text
KoBEST average, KoGPT2 base + SCRIPT:
  Jamo Principles + CrossAttention = 73.85
  Stroke                         = 72.36
  BTS                            = 71.97
  Character                      = 69.29
  Subword                        = 67.92

KoCommonGen:
  1.4~3.5%p 평균 개선, 특히 BLEU/METEOR/ROUGE local n-gram 지표에서 큼

Kor-Learner GEC:
  3.2%p 이상 개선, particle·ending·conjugation 오류 비중이 높은 과제
```

이는 자모 구조가 단순 parameter 증가 이상의 유효한 inductive bias라는 증거다. 그러나 저자도 생성 이득의
원인을 자모 조립순서와 token-by-token decoding의 정렬로 추정할 뿐, 더 깊은 분석이 필요하다고 적었다.

## route-mediation 비식별성

Cycle251의 target-open correct address를 `A*`, target 전 공통 prefix를 `X`, canonical 자모 proper-part를
`G`, pretrained semantic body를 `B`, task output을 `Y`라 하자. GLIM route 증거가 되려면 최소한

```text
I(A* ; G_TRUE | X, B)
  > I(A* ; G_SHUFFLE | X, B)

I(A* ; G_TRUE | X, B)
  > I(A* ; G_TOKEN | X, B)
```

또는 같은 의미의 causal route intervention을 측정해야 한다. 반면 SCRIPT가 측정한 것은 대체로

```text
Delta task = Score(Y | B + G_TRUE) - Score(Y | B)
```

다. `Delta task > 0`은 `G`가 local spelling, 활용, output legality, optimization conditioning 중 하나만
개선해도 성립한다. 따라서 이것만으로 `G -> A* -> Y` route mediation의 크기를 식별할 수 없다.

SCRIPT에는 dynamic fact ledger, memory-row address, target-open address label, prefix route entropy 측정이
없다. 절제표도 Jamo/Stroke/Cji/BTS/Character/Subword/Word와 compression/fusion 방식을 비교할 뿐,
arity·length·frequency가 맞는 random legal SHUFFLE와 TOKEN control은 없다. NLU/HellaSwag/WiC 향상이 있어도
그 문맥 선택은 fused vector와 pretrained Transformer가 수행하므로 GLIM 고유 route로 귀속할 수 없다.

## morphology-address 이식 감사

가장 그럴듯한 이식은 활용형을 자모 법칙으로 canonical stem address에 정규화하고 exact ledger를 읽는 것이다.
그러나 이것은 이미 봉인된 계열이다.

```text
Cycle25:  morphology rewrite는 GLIM-C rule이나 unsupervised binding이 없음
Cycle74:  morphology normalizer + exact ledger = BLOCKED_REPEAT
          persistent connection local 대비 -0.078558 BPC
          echo TRUE 고유 margin은 SHUFFLE +0.005760, TOKEN +0.003894 BPC
Cycle86/90/159:
          jamo 양성은 local morphology sharing 또는 vector body로 환원
Cycle227: repeated stem/lemma는 literal cache·morphology ledger로 환원
```

SCRIPT의 더 강한 downstream 표는 이 route invariant를 바꾸지 않는다. 성공원인을 존중한 올바른 채택은
`GLIM-C의 형태·합법 조립 bias`이고, 같은 형태 정규화 장부를 GLIM-P 새 의미기관으로 재실험하는 것은
실패 반복이다.

## discrete class/graph 후보로 이동한 결과

자모 vector를 버리고 `raw proper-part -> discrete semantic class -> graph row`로 바꾸면 runtime vector는
없앨 수 있다. 하지만 class가 future distribution에서 유도되면 CSSR/HMM/topic/predictive quotient이고,
word별 고정 class면 TOKEN codebook lookup이며, graph edge가 exact occurrence equality면 literal ledger다.
형태 class만 쓰면 위 morphology-address 반복이다.

따라서 discrete라는 형식만으로는 새 가설이 아니다. 새 class/graph가 되려면 class label보다 먼저 raw
source와 later query 양쪽에서 독립 계산되는 observable cue가 있어야 하고, 그 cue가 `A*`의 엔트로피를
controls보다 줄여야 한다. 이 조건이 없으면 class/graph는 route를 발명하지 않고 이름만 저장한다.

## 여섯 메커니즘 감사

```text
State:
  SCRIPT = pretrained vector hidden; GLIM 후보에는 route law U + exact residual ledger E가 필요.

Write(address,value):
  SCRIPT에는 dynamic address/value write가 없음.
  morphology-normalized address는 기존 Cycle74 반복.

Compose(S_A,S_B):
  SCRIPT의 GRU/convolution/pooling은 dense representation composition.
  독립 ledger state의 exact union/replay 증거가 아님.

Read(query,state):
  SCRIPT는 fused embedding을 Transformer가 읽음.
  prefix-identifiable sublinear ledger Gather가 없음.

Credit:
  downstream task loss는 있음.
  address-route mediation과 TRUE/SHUFFLE/TOKEN ownership credit은 없음.

LegalOutput:
  자모 조립순서는 GLIM-C에 유효한 양성.
  비국소 relation Read의 양성은 아님.
```

## 근본·형식·공학 카드

```text
근본 구조:
  SCRIPT에서는 raw 자모가 dense subword vector로 압축된 뒤 pretrained vector body에 들어간다.
  사용자의 "GLIM 비트가 전처리에서 소실되면 안 됨" 조건을 충족하지 않는다.

형식 계약:
  downstream score gain과 route entropy reduction을 분리한다.
  새 후보는 A* 또는 deployable candidate set을 정의하고 target-before mediation을 측정해야 한다.

공학 분석:
  SCRIPT는 full character Transformer보다 효율적이나 base Transformer self-attention은 그대로다.
  장부의 rows, route index, candidate scan, law/exceptions total bytes를 측정하지 않는다.

성공원인에서 보존할 것:
  canonical 자모 조립이 local form variation을 공유하고 output/compiler 비용을 줄이는 원리.

반복 금지:
  morphology normalizer+ledger, fixed discrete word class, predictive quotient, vector fusion을
  새 GLIM semantic route로 재명명.
```

## 판정

```text
맞음:
  한글 proper-part는 실제 local 형태·활용·생성 inductive bias다.
  learner와 semantic store를 역할분리하는 설계에는 참고가 된다.

틀림:
  SCRIPT의 NLU/NLG 향상이 자모가 비국소 ledger address를 선택했다는 증거라는 해석.
  morphology-normalized exact ledger를 새 GLIM-P 후보로 다시 여는 것.

새로 확정:
  일반 downstream gain은 prefix route mediation을 식별하지 못한다.
  discrete class/graph도 observable two-sided route cue 없이는 TOKEN/predictive quotient/ledger 중 하나다.

미확인:
  target 전 raw GLIM cue가 natural nonlocal row entropy를 controls보다 크게 줄이는 제4 양성.
```

따라서 코드·CPU·GPU를 열지 않는다. 다음 탐색은 자모 표현 성능표가 아니라, **동일 natural corpus에서
source/query 두 관측이 shared latent row를 독립 식별하고 raw symbolic feature의 route mediation을 random
isomorphism보다 직접 분리한 연구**로 제한한다.

## 1차 출처

- Kim et al., *SCRIPT: A Subcharacter Compositional Representation Injection Module for Korean Pre-Trained
  Language Models*, Findings of ACL 2026: https://aclanthology.org/2026.findings-acl.104/

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE25_MORPHOPHONOLOGICAL_REWRITE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE74_MORPHOLOGICAL_ROLE_ADDRESS_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE159_JAMO_LM_EVIDENCE_CONTROL_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE210_LITERAL_CARRIED_HBR_AND_LEARNED_CODE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE213_FINITE_STATE_ROUTE_FACTORISATION_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE227_NATURAL_CONTENT_IDENTITY_WITNESS_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE251_PREFIX_IDENTIFIABLE_ROUTE_CREDIT_BOUND_2026-08-30.md`
