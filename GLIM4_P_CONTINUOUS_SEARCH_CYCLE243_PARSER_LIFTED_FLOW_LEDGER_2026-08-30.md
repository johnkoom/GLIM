# GLIM4-P 연속탐색 Cycle 243 — 문법상태 승강 유량장부

작성일: 2026-08-30  
후보명: `GLIM4-A/PC-FCEL` — Parser-Conditioned Flow-Conserved Exact Ledger  
판정: `NEW_GLIM_DERIVED_LEDGER_FACTORIZATION__EXACT_PREDICTION_PRESERVED__VALUE_GAIN_MUST_PAY_LIFTED_TOPOLOGY`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
GLIM_P_READY_FOR_APPROVAL = NO
```

## 성공 원인에서 세운 가설

GLIM4-01의 현재 order-64 장부는 같은 64-bit suffix에서 일어난 사건을 모두 합친다. 그러나 GLIM-C는
각 bit를 읽을 때 최소 실행문법의 현재 state `q`도 정확히 안다. 이 state는 외부 parser나 embedding이
아니라 이미 합법 출력을 위해 실행 중인 `240-state / 59-choice-state` compiler state다.

따라서 원래 de Bruijn vertex `x`를 다음처럼 승강한다.

```text
old vertex:       x                    (최근 64 raw GLIM bits)
lifted vertex:   (x,q)                 (같은 suffix + GLIM-C state)
edge:            (x,q,b) -> (succ(x,b), delta(q,b))
```

`delta`는 고정 compiler transition이라 destination state를 별도 학습하거나 저장하지 않는다. 같은 `x`에서
0과 1이 모두 관측돼도 서로 다른 `q`에서 각각 한 갈래였다면, 기존 graph의 branching은 의미 불확실성이
아니라 **문법 phase를 합쳐 생긴 branching**이다. `(x,q)` lift는 이 혼합을 exact하게 분리한다.

## exact 보존 정리

lifted support graph의 incidence matrix를 `B_Q`, edge multiplicity를 `f_Q`, corpus boundary를 `b_Q`라 하면

```text
B_Q f_Q = b_Q
mu_Q = E_Q - V_Q + C_Q
```

다. component별 deterministic spanning forest와 chord multiplicity, boundary가 있으면 모든 tree count를
postorder로 유일하게 복원한다. 기존 장부의 count는 projection으로 정확히 돌아온다.

```text
n(x,b) = sum_q f_Q(x,q,b)
```

그러므로 `n(x,0), n(x,1)`로 계산한 KT posterior와 GLIM4-01/LCC의 BPC는 bit-exact 동일하다. 이 후보는
grammar state별 posterior를 쓰지 않는다. 그것은 이미 닫힌 grammar×suffix predictor를 반복하기 때문이다.

## 언제 실제로 작아지는가

binary support에서 branching vertex 수를 `B`, outdegree 0인 sink 수를 `Z`라 하면 정확히

```text
mu = E - V + C = B - Z + C
mu_Q - mu = (B_Q-B) - (Z_Q-Z) + (C_Q-C)
```

다. 따라서 component·sink 증가까지 포함한 lift의 count-value 이득은 다음 사건에서만 생긴다.

```text
projected x:      b=0, b=1 모두 관측되어 branching
lifted (x,q_0):  b=0만 관측
lifted (x,q_1):  b=1만 관측
```

반대로 다음은 이득이 아니다.

- `q`가 모든 `x`에서 이미 유일하면 원 graph와 동형이다.
- 같은 `(x,q)` 안에서 계속 branching하면 cycle 자유도가 줄지 않는다.
- pure vertex만 여러 `q`로 복제되면 topology만 커진다.

phase-confounded branching 감소가 lifted component/sink 증가를 이겨 `mu_Q < mu`여야 count 자유도가 줄어든다.
그 뒤에도 정확한 승격 조건은 `chord/boundary 절감 bits > q-lift support와 Read mapping 증가 bits`다.
`mu_Q`만 작다고 성공이 아니며 address·topology·checkpoint를 전부 총장부에 포함한다.

그래도 이득 근거가 0은 아니다. GLIM 최소문법 240 states 중 choice state는 59개뿐이다. 관측된 forced-state
vertex `(x,q)`는 합법 next bit가 하나라 outdegree 2가 될 수 없다. 따라서

```text
B_Q <= lifted support 중 choice-state vertex 수
forced-state vertex의 branching 기여 = 0
```

가 구조적으로 성립한다. 기존 `x` graph에서는 서로 다른 forced/choice phase가 같은 suffix key에 합쳐져
branching을 만들 수 있다. 이는 GLIM4의 확인된 성공원인인 forced-transition 제거를 **확률 출력뿐 아니라
장부 자유도 제거에도 재사용**하는 방향이다. 실제 corpus에서 그 질량이 얼마인지는 아직 미확인이다.

## prefix-free와 동기화 경계

GLIM codeword의 최대 길이는 59 bits라 64-bit suffix 안에 실제 codeword boundary가 하나 이상 존재한다.
그러나 prefix-free라는 사실만으로 그 boundary alignment가 suffix 자체에서 유일하게 복원되지는 않는다.
payload 내부에 다른 합법 시작처럼 보이는 bit열이 있을 수 있기 때문이다.

GLIM special code만으로 명시 반례가 생긴다. special ID 1과 2의 합법어는 각각 `00001`, `00010`이다.

```text
... 00001 | 00001 | 00001 ...
한 bit 이동
... 00010 | 00010 | 00010 ...
```

동일한 주기 bit열이 서로 다른 합법 boundary phase를 가지므로 GLIM code는 prefix-free지만
self-synchronizing/comma-free는 아니다. 따라서 유한 suffix 길이를 늘리는 것만으로 q 유일성을 일반 보장할
수 없고, 실제 corpus의 `(x,q)` support를 장부비용에 포함해야 한다.

따라서 `q는 64-bit key에서 공짜로 재계산된다`고 가정하지 않는다. 실제 이득 계산은 다음 둘을 분리한다.

```text
key-unique q:       q 저장비 0, lift도 사실상 원 graph와 동형
ambiguous q per x:  active-q support/mapping 비용을 반드시 저장
```

count를 본 뒤 고빈도 edge가 tree가 되도록 forest를 고르면 forest 선택 description cost도 내야 한다. 허용되는
forest는 `(support topology, fixed compiler, fixed tie-break)`만으로 decoder가 재계산하는 방식뿐이다.

## 여섯 메커니즘

```text
State:
  full lifted support (x,q,b)
  + deterministic forest
  + chord multiplicity
  + corpus boundary
  + x -> active q mapping
  + order20 fallback + GLIM-C.

Write(address,value):
  raw GLIM bit를 순차 실행하면서 현재 compiler q와 order64 x의 edge count를 증가시킨다.

Compose(S_A,S_B):
  character-boundary chunk의 lifted counts를 합하고 양쪽 64-bit fringe를 replay한다.
  chunk 경계 q=root이므로 숨은 parser alignment를 추측하지 않는다.

Read(query,state):
  query x의 active q subrow count를 exact 복원해 bit별로 합산한 뒤 기존 KT posterior를 반환한다.

Credit:
  prediction NLL은 기존과 exact 동일하다. total artifact bytes, load RSS/time, random-read p95만 줄여야 한다.

LegalOutput:
  canonical GLIM prefix-free grammar의 exact terminal normalization을 그대로 사용한다.
```

## 중복 감사

- Cycle230의 `(grammar state, suffix)` 장부는 q별 posterior를 읽는 predictor라 GACTM/CTW 또는 token-context
  trie로 환원됐다. PC-FCEL은 q별 확률을 출력하지 않고 split count를 다시 합쳐 기존 posterior를 보존한다.
- U-FCEL은 `(x,b)` 유량만 썼다. PC-FCEL은 GLIM-C의 실제 state transition으로 phase-confounded branching을
  분리하므로 상태공간과 반증 조건이 다르다.
- learned clustering, Hamming similarity, suffix retrieval, 외부 parse는 없다.

## 실행 전 one-shot gate

현재 frozen count 장부에는 q별 occurrence가 없으므로 raw training stream을 다시 한 번 replay해야 한다.
코드나 CPU replay 전에 다음 gate를 고정한다.

```text
1. TRUE/TOKEN/SHUFFLE 모두 같은 240-state compiler와 같은 raw train 크기를 사용.
2. projected (x,b) count를 기존 full count와 전수 exact 대조.
3. V_Q,E_Q,C_Q,mu_Q, q-unique 비율, phase-confounded branching 수를 모두 공개.
4. support + q mapping + chord + boundary + checkpoint + order20을 포함한 total bytes 보고.
5. TRUE total <= 70,000,000 B이며 U-FCEL/SDTL best보다 작아야 장부 후보 생존.
6. load-reconstruct peak RSS <= 2 GiB, elapsed <= 20 min, 65,536 query p95 <= 8 us.
7. GLIM 소유는 TRUE normalized total bits/active-row가 best SHUFFLE/TOKEN보다 >=0.03 작을 때만 인정.
```

5~7 중 하나가 실패하면 q grouping, context 길이, forest score, active threshold를 바꿔 반복하지 않는다.

## 근본·형식·공학 판정

```text
맞음:
  GLIM-C state는 이미 실행 중이며 raw suffix가 합쳐버린 문법 phase를 손실 없이 분리할 수 있다.
  lifted path-flow의 chord와 boundary만으로 원래 예측 count를 exact 복원할 수 있다.
  59개 choice state 밖의 forced-state lifted vertex는 branching count 자유도를 만들지 않는다.

틀림:
  prefix-free이므로 q가 언제나 64-bit suffix에서 유일하다.
  64보다 긴 suffix만 쓰면 parser phase가 일반적으로 자동 복구된다.
  q lift가 자동으로 cycle 자유도나 총장부를 줄인다.
  이 exact codec이 새 의미학습 또는 BPC 향상이다.

미확인:
  TRUE의 phase-confounded branching 절감이 q-support 증가비용보다 큰가.
  matched controls보다 canonical GLIM에 유의하게 더 유리한가.
```

PC-FCEL은 사용자 제안의 **GLIM bit Write + GLIM 구조 장부**를 직접 결합한 새 exact storage factor다.
학습기의 동적 의미·관계 law는 여전히 비어 있으므로 GLIM-P 전체 후보로 승격하지 않는다.

Cycle244의 후속 정보하한에 따라 `mu_Q` 감소만으로 GLIM 고유 압축을 주장하지 않는다. 모든 lifted state를
복원하면 base count에 필요 없는 q-decomposition 정보도 전송하므로, 세 base codec보다 작은 실제 총바이트를
보일 때만 engineering codec으로 생존한다.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE240_FULL_SUPPORT_FLOW_LEDGER_REFINEMENT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE241_FLOW_CONSERVATION_LEARNER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE230_BOUNDARY_CONTEXT_CHOICE_LEDGER_REPEAT_BLOCK_2026-08-30.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT.py`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE244_LIFTED_LEDGER_INFORMATION_BOUND_2026-08-30.md`
