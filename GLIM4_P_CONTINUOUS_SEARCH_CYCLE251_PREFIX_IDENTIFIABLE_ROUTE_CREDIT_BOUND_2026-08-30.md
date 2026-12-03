# GLIM4-P 연속탐색 Cycle 251 — prefix 식별가능 route-credit 하한

작성일: 2026-08-30  
판정: `NEW_ROUTE_CREDIT_BOUND__TARGET_MATCH_SUPERVISES_AN_ADDRESS_ONLY_WHEN_THE_PREFIX_IDENTIFIES_IT__NO_READY_CANDIDATE`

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
  raw GLIM 문자-비트와 합법 실행을 보존하면서 learner가 relation route를 배우고,
  exact ledger가 사실·예외를 저장하며, current prefix가 필요한 행만 선택 읽게 한다.

현재 병목:
  미래 target으로 correct memory row를 사후 표시할 수는 있지만,
  target 전 prefix에 그 row를 고를 정보가 충분한지는 별도 문제다.

이번 진전:
  target-open address teacher와 causal route learner를 분리하고,
  prefix가 route를 식별하는 데 필요한 정보량 하한을 고정한다.
```

## 새 문헌이 확인한 좋은 설계 원리

ICLR 2026 Limited Memory Language Models는 linguistic pattern과 factual value를 분리한다. factual value를
외부 database에 두고, retrieved value를 training loss에서 전략적으로 mask해 모델이 parameter에 사실을
암기하는 대신 targeted lookup을 하게 했다. 작은 model+명시 fact store가 더 큰 LM과 경쟁할 수 있다는
결과는 사용자 제안의 다음 역할분리를 독립적으로 지지한다.

```text
learner = 공통 언어법칙과 lookup policy
ledger  = 수정 가능한 factual value
```

같은 학회의 memorize-then-generalize 연구도 무의미 key에 subject-object fact를 먼저 암기한 뒤, semantic
prompt 소량으로 key를 재해석할 수 있음을 보였다. TokMem은 reusable procedure를 하나의 trainable memory
token에 넣어 procedure index와 control signal을 겸하게 했다.

그러나 세 결과 모두 address 증거를 raw next-text에서 발명하지 않는다.

```text
LMLM:      external database와 retrieval query
Rote:      synthetic key + semantic prompt fine-tuning
TokMem:    supplied procedure identity token
```

body도 Transformer/dense representation이다. 따라서 architecture의 역할분리는 양성이지만 GLIM-P의
raw route birth 증거는 아니다.

## tempting GLIM 이식 — 반복값을 route teacher로 사용

raw corpus에서 later target span `Y_t`가 과거 memory row `j`의 value와 같으면

```text
A_t* = j such that value(j) = Y_t
```

를 positive route label로 만들 수 있다. target span은 natural data이므로 별도 human annotation은 없다.
learner가 `prefix X_<=t -> A_t*`를 배우고 ledger가 raw GLIM value를 보존하면 겉으로 여섯 메커니즘을
채울 수 있다.

하지만 `A_t*`는 target을 본 뒤 정의한 **target-open address**다. causal deployment에서 사용할 수 있는
관측은 `X_<=t`뿐이다. 반복값은 correct row가 존재함을 보이지만 prefix가 어느 row인지 알려준다는 뜻은
아니다.

## route 식별 정보하한

target-open oracle이 고른 주소를 random variable `A`라 하고 current prefix 관측을 `X`, active candidate
row 수를 `M`이라 하자. causal router `r(X)`의 주소 오류율이 `epsilon`이면 Fano 하한으로

```text
I(A ; X) >= log2(M) - h2(epsilon) - epsilon*log2(M-1)
```

가 필요하다. GLIM proper-part `G`가 prefix 안에서 추가 route 증거를 제공한다는 주장은

```text
I(A ; G_TRUE | X_common)
  > I(A ; G_SHUFFLE | X_common)

I(A ; G_TRUE | X_common)
  > I(A ; G_TOKEN | X_common)
```

로만 인정할 수 있다. target 뒤 exact match가 100%여도 이 conditional information이 0이면 causal router의
최선은 candidate prior이며, 장부가 커질수록 필요한 `log2(M)` route bit만 늘어난다.

즉 training target은 Credit를 줄 수 있지만 **prefix-identifiable address family**를 대신 만들지는 못한다.

## 기존 직접 결과와 일치

```text
121B exact output socket:
  target address oracle 100%
  실제 aligned selector 27.6042%

Structural Episode Pointer:
  generic gain 약 +0.13 BPC
  TRUE 고유 gain +0.002254/+0.001829 BPC

target-free OOV/conflict router:
  canonical 고유분 관문 미달 또는 실패

PCBR counterfactual route:
  네 cell을 전부 펼친 teacher조차 LOCAL보다 -0.000105 BPC
```

이는 target-open headroom과 causal route ownership이 다른 양이라는 직접증거다.

## 세 후보군 환원

### A. 예측오차·surprise signature

Predictive Error Clock 10M은 TRUE EVENT-RAW `+0.422521 BPC`였지만 SHUFFLE/TOKEN이
`+0.505156/+0.591585`로 더 컸다. 오류는 GLIM relation이 아니라 generic predictor failure를 표시한다.
주소 서명으로 다시 열지 않는다.

### B. 형태군·담화 짝표지

repeated stem은 literal/morphology ledger, anaphora·case·correlative marker는 finite candidate feature,
quotation·definition은 parse 또는 sparse explicit route다. CARO는 exact role cell과 Compose를 만들었지만
nonlocal proof mass `0.6561%`, TRUE gain `-0.001561 BPC`였다. 같은 표면군을 확장하지 않는다.

### C. repeated-value masked lookup

exact 반복이면 induction-head/cache/Infini-gram과 같은 self-cue route다. partial GLIM pointer의 기존 고유
증분은 `0.03 BPC`보다 한 자릿수 작았다. 반복 target을 loss에서 mask해도 route invariant는 바뀌지 않으며,
masking 자체는 새 source-query cue가 아니다.

## 여섯 메커니즘 감사

```text
State:
  route learner U + exact GLIM value ledger E + legal compiler state.

Write(address,value):
  past value를 E에 저장할 수 있다. address family는 target 전에 정의돼야 한다.

Compose(S_A,S_B):
  fixed U와 ledger union은 가능하다. target-derived address relabeling은 segment 독립 Compose가 아니다.

Read(query,state):
  r(raw prefix)가 candidate row를 고른다. Fano 하한만큼 prefix route evidence가 필요하다.

Credit:
  future target match는 선택된 address를 사후 평가할 수 있다.
  candidate/address family의 birth와 prefix 식별성은 별도 검증한다.

LegalOutput:
  retrieved raw GLIM value와 local base를 GLIM-C에서 합법적으로 정규화한다.
```

## 근본·형식·공학 카드

```text
근본 구조:
  ledger value와 route feature에서 raw GLIM literal이 online으로 남아야 한다.

형식 계약:
  train의 target-open A*와 inference의 prefix-only r(X)를 혼동하지 않는다.
  Compose와 평가에서는 future target 사용 0을 보장한다.

공학 경로:
  learner가 M개 row 중 작은 list를 고를 때만 전수 scan을 줄인다.
  route index, candidate rows, masked fact store를 total bytes에 모두 센다.

generic 부분:
  external DB lookup, target masking, induction head, pointer/cache, Transformer router.

GLIM 고유분:
  raw canonical proper-part가 target 전 address uncertainty를 controls보다 줄이는 conditional route bits.

미확인:
  자연 nonlocal 질량 5% 이상에서 incremental ownership 0.03 BPC를 만들 만큼 큰 prefix route information.
```

## 판정

```text
맞음:
  작은 learner와 큰 editable fact ledger의 분리는 실제 강한 설계 원리다.
  future target은 route Credit를 줄 수 있다.

틀림:
  repeated target match가 causal query address를 자동 제공한다.
  target-open oracle headroom을 deployable GLIM route 성능으로 계산한다.
  value masking만으로 exact-copy pointer가 GLIM 고유 semantic learner가 된다.

미확인:
  current raw GLIM prefix가 active relation row identity를 controls보다 충분히 많이 줄이는 natural law.
```

따라서 masked-value lookup 코드는 열지 않는다. 다음 비동형 후보는 target을 보기 전에 정의되는 raw cue `C_t`가
있고, `H(A_t*|C_t)`를 크게 줄이며, cue가 단순 exact copy·marker·parser·vector similarity가 아님을 먼저
보여야 한다. 그 뒤에만 learner+FPE/SDTL/RPPER residual ledger 결합을 사전등록한다.

## 1차 출처

- Zhao et al., *Pre-training Limited Memory Language Models with Internal and External Knowledge*:
  https://proceedings.iclr.cc/paper_files/paper/2026/hash/61f527a737e4ba61f3e10d6c3f0c4b55-Abstract-Conference.html
- Wu et al., *Rote Learning Considered Useful: Generalizing over Memorized Data in LLMs*:
  https://proceedings.iclr.cc/paper_files/paper/2026/hash/08a362bd4ae1934e099ce025f06039fe-Abstract-Conference.html
- Wu et al., *TokMem: One-Token Procedural Memory for Large Language Models*:
  https://proceedings.iclr.cc/paper_files/paper/2026/hash/372cb7805eaccb2b7eed641271a30eec-Abstract-Conference.html

## 내부 근거

- `GLIM4_01_PREDICTIVE_ERROR_CLOCK_판정.md`
- `GLIM4_02_POST_PCBR_COUNTERFACTUAL_MARGINAL_CREDIT_AUDIT_2026-08-27.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE100_SYMBOL_ABSTRACTION_INDUCTION_RETRIEVAL_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE208_EXACT_SELF_CUE_SUCCESS_CAUSE_REAUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE227_NATURAL_CONTENT_IDENTITY_WITNESS_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE250_QUERY_SET_CONDITIONAL_LEDGER_CODE_BOUND_2026-08-30.md`
- `GLIM4_P_CARO_1M_VERDICT_2026-08-29.md`
