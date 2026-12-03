# GLIM4-P 연속탐색 Cycle 216 — 보존·쓰기 분리와 supplied route 감사

날짜: 2026-08-30  
판정: `SECONDARY_SUCCESS_PRINCIPLE_FOUND__DECOUPLE_RETENTION_AND_WRITE__GATHER_ROUTE_STILL_SUPPLIED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트와 합법 실행·조립이 소실되지 않은 채 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 predictor를 찾는다.

현재 미해결 병목:
  learner=Route/Law, ledger=Value/Exception 역할은 고정됐지만 raw source와 later query를
  같은 nonlocal relation row로 보내는 observable Gather law가 없다.

이번 직접 질문:
  2026년 최신 memory layer·native-discrete SSM·index memory·spiking sequence memory가
  이 route를 새로 제공하는가.

직접 측정값:
  key/query/index가 raw GLIM에서 자생하는지, relation state와 total cost가 무엇인지,
  TRUE/SHUFFLE/TOKEN에서 다른 예측을 하는지.

범위 이탈 방지:
  WikiText PPL이나 recall accuracy 자체를 GLIM 증거로 세지 않고 route provenance만 감사한다.
```

## 1. Memory by Design — uncertainty는 write 품질을 고치지만 route는 vector다

Dowling et al.(2026)은 memory mean뿐 아니라 covariance를 전파해 이미 확실한 key 방향은 덜 쓰고,
불확실한 방향에 더 쓰는 exact Bayesian update를 도출했다. 성공원인은 단순 surprise gate가 아니라
`어느 address 방향이 얼마나 해결됐는지`를 별도 상태로 보존한 것이다.

그러나 실제 상태와 route는 다음이다.

```text
mean memory       M_t in R^(D x m)
uncertainty       P_t in R^(D x D)
write key/value   k(x_t), v(x_t)
read query        q(x_t)
read              M_t^T q_t
```

`k,v,q`는 learned maps가 만든 실수벡터고, covariance는 그 key geometry의 충돌을 조절한다. raw GLIM
relation address를 만들지 않는다. GLIM ledger에 옮기면 address가 이미 주어졌을 때 row별 posterior
uncertainty/count를 정확히 보존하는 Aggregate/Write 개선이다.

## 2. Naju — independent retention/write는 실제 자연 LM 양성이다

Naju는 recurrent update를

```text
x_n = f_n * x_(n-1) + i_n * (B_n u_n)
```

로 두고 retain gate `f_n`과 write gain `i_n`을 독립화했다. complementary single gate의
`|r|+w <= 1` 제약을 제거해 장기 보존과 새 덮어쓰기를 동시에 개선했다.

논문 내부의 정확한 범위는 다음과 같다.

- WikiText-103, 1.2B token, width 256에서 test PPL `26.20`으로 Transformer `26.53`보다 낮았다.
- 그러나 parameter는 Naju `18.8M`, Transformer `17.6M`으로 같지 않았다.
- width 512에서는 Transformer `20.41`, Naju `20.49`; width 1024에서는 `17.50` 대 `17.82`로
  Transformer가 다시 앞섰다.
- GPT-2 BPE token embedding, real hidden state, learned input/write/read projections를 쓴다.

따라서 `보존문과 쓰기문 분리`는 새로 강화된 성공원리지만 GLIM 고유 Gather는 아니다. 과거 GDN2의
separate erase/write preflight도 같은 vector-state 갈래였고 성능판정 전에 direct gate가 막혔다.
Naju 결과가 그 일반 원리의 가능성은 높였지만 raw GLIM address birth를 추가하지는 않는다.

## 3. stimulus-invariant index code — stable scaffold지만 query가 supplied다

Li et al.(2026)의 free-recall network는 temporal-context 대신 list item의 studied position을 나타내는
stimulus-invariant index code를 학습했고, 이 stable scaffold가 순차회상을 개선했다. 유효한 원리는
`content와 index를 분리하면 여러 item을 덜 간섭하게 보존한다`는 것이다.

그러나 list phase와 ordinal position은 task가 제공한다. 자연 다음-bit query에서 어느 과거 ordinal을
읽을지는 별도 문제다. GLIM에 옮기면 fixed-lag/position tape 또는 corpus occurrence address이고,
Cycle207의 supplied cue와 Cycle208의 exact address 경계를 넘지 못한다.

## 4. BSSM — sparse synapse는 context ledger를 분산할 뿐이다

Zhang et al.(2026)의 BSSM은 item을 sparse minicolumn code로 바꾸고, adjacent-item context를 distal
dendrite connection에, sequence를 proximal connection에 저장한 뒤 가장 많은 context가 맞는 output을
고른다. CBT retrieval robustness는 양성이지만 다음으로 환원된다.

```text
encoder          = learned sparse item code
memory           = context/sequence synapse ledger
Gather           = current context coincidence
Aggregate        = matching-context winner
```

이는 Cycle122 active-dendrite conjunction과 Cycle62 sparse TCAM/SNN의 같은 상태대수다. synapse 위치가
row 파일 대신 distributed connection일 뿐 relation 정보와 supplied item/context cue는 남는다.

## 공통 환원

| 최신 방법 | 실제로 개선한 것 | route 선행조건 | GLIM 판정 |
|---|---|---|---|
| Bayesian Layer | 충돌 방향의 uncertainty-aware Write | learned real key/query | vector route supplied |
| Naju | retention과 overwrite의 gate 충돌 제거 | token embedding + learned projections | generic SSM body |
| index-code recall | content/index 분리와 stable scaffold | list ordinal/phase | supplied position cue |
| BSSM | sparse context coincidence와 sequence replay | item code + adjacent context | synaptic ledger |

네 방법 모두 **주소가 있는 뒤** 보존·쓰기·충돌·회수를 개선한다. 어느 것도 raw passive text에서
relation membership과 later query를 공동 생성하지 않는다.

## 새로 보존할 보조 불변량

Cycle215 역할분리를 다음처럼 한 칸 더 세분한다.

```text
Route/Law        : 어느 relation row인가
WriteGain        : 새 evidence를 얼마나 쓸 것인가
Retention        : 이미 확실한 relation을 얼마나 보존할 것인가
Value/Exception  : relation content와 law residual
Aggregate        : 선택 row의 evidence 결합
GLIM-C           : legal output
```

`WriteGain`과 `Retention`을 하나의 complementary gate로 묶지 않는 것은 타당하다. 그러나 Route가 없는
상태에서 이 둘을 먼저 구현하면 GDN/RWKV/SSM/시냅스 튜닝 반복이다.

## 여섯 메커니즘 감사

```text
State:
  최신 방법은 real matrix/covariance, recurrent vector, ordinal code, synaptic graph 중 하나다.

Write(address,value):
  uncertainty와 independent write는 유효하지만 address는 vector key·ordinal·item code가 선행한다.

Compose(S_A,S_B):
  Bayesian/Naju hidden은 순차 scan이고, index/synapse는 occurrence ledger union이다.
  raw block summary의 GLIM-specific exact Compose는 없다.

Read(query,state):
  learned q, requested ordinal, exact/sparse context가 query를 공급한다.

Credit:
  LM loss·recall reward·STDP는 주어진 route를 강화하지만 relation variable을 발명하지 않는다.

LegalOutput:
  모두 token/item output이며 GLIM-C는 별도로 붙여야 한다.
```

## 근본·형식·공학 카드

- 근본 구조: raw GLIM proper-part는 네 방법의 reported key/query에 사용되지 않았다.
- 형식 계약: distinct relation retrieval은 route/key information을 별도 보존해야 한다.
- 공학 경로: independent retention/write는 route가 생긴 뒤 interference를 줄이는 2차 모듈 후보다.
- generic 부분: Bayesian covariance, gated recurrence, ordinal scaffold, sparse synapse.
- GLIM 고유분: 없음. fixed compiler와 named wire를 붙인다는 제안만으로는 TOKEN simulation을 못 깬다.
- 미확인 주장: raw GLIM route가 생긴 뒤 independent retain/write가 total BPC·memory를 추가로 개선하는지.

## 판정

```text
맞음:
  relation address가 생긴 뒤에는 retention과 write를 분리하고 uncertainty를 보존하는 편이 강하다.

틀림:
  Naju의 native-discrete, index code, sparse spike라는 이름이 무벡터 GLIM route를 제공한다는 주장.

새 진전:
  Route/Law와 Value/Exception 사이에 WriteGain과 Retention을 독립 축으로 고정했다.

아직 없음:
  raw GLIM source/query가 같은 nonlocal relation address를 자생시키는 observable Gather law.
```

따라서 `GLIM-Naju`, separate-gate SNN, covariance ledger 코드를 열지 않는다. 다음 증거원은 route를
이미 가진 memory update가 아니라 **raw observation에서 shared discrete key를 식별하는 법**이어야 한다.

## 1차 출처

- Dowling et al., *Memory by Design: Probabilistic Sequence Layers*: https://arxiv.org/abs/2605.31163
- Lim & Yoon, *Naju: A Native Discrete State-Space Model with Independent Retention and Writing*: https://arxiv.org/abs/2607.21000
- Li et al., *A neural network model of free recall learns multiple memory strategies*: https://www.nature.com/articles/s42256-026-01274-0
- Zhang et al., *A bionic spiking sequence memory model with minicolumns, dendrites and oscillation for text retrieval*: https://doi.org/10.1016/j.eswa.2026.131867

## 내부 근거

- `GLIM_78_GDN2_SEPARATE_ERASE_WRITE_PREFLIGHT_ATTEMPT2.json`
- `GLIM3_701_TAPES_판정.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE62_SYMBOLICLIGHT_TCAM_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE122_SYNAPTIC_DISTRIBUTED_MEMORY_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE207_CUE_DYNAMICS_SEPARATION_AND_MISSING_CUE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE215_LEARNER_LEDGER_NONREDUNDANCY_GATE_2026-08-30.md`
