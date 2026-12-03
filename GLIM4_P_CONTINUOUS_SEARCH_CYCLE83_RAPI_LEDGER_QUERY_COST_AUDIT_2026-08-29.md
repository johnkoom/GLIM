# GLIM4-P 연속탐색 Cycle 83 — RAPI 장부·질의·비용 보정감사

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `PAPER_MECHANISM_SURVIVES__PARAMETER_ECONOMY_PLAUSIBLE__TOTAL_MEMORY_AND_NATURAL_ORACLE_MISSING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  GLIM 문자-비트 직접치환과 합법 실행·조립을 소실하지 않고,
  동적 문맥관계를 학습·보존·선택 읽기하는 고유 일반 예측기관을 만든다.

현재 병목:
  RAPI의 작은 공유 rule bank가 큰 occurrence 장부를 실제 생성법칙으로 압축하는지,
  decoder가 아니라 causal law가 현재 next-choice query를 만들 수 있는지 미확인이다.

이번 감사의 직접 메커니즘:
  parameter, 현재 문맥 작업장부, 학습자료를 분리하고,
  exact reconstruction의 정보하한과 next-choice proof reachability를 계약으로 추가한다.

직접 측정값:
  Theta bytes, W_n bytes와 성장률, total deployed bytes, proof reachability,
  argument necessity, nonlocal mass, TRUE/SHUFFLE/TOKEN NLL·MDL.

우회 방지:
  응용·새 벤치마크가 아니라 RAPI의 State/Read/공학비용을 직접 감사한다.
```

## 판정 1 — 큰 장부와 작은 파라미터는 양립한다

다음 세 비용은 같은 것이 아니다.

```text
P = bits(Theta)
    배포되는 encoder/decoder/causal rule bank와 weight.

W(n) = bits(M_n + index_n + proof_cache_n)
       길이 n인 현재 문맥을 처리하는 작업장부.

D = training corpus bytes
    학습 뒤 조회하지 않으면 배포비용이 아니지만,
    추론 때 검색하면 external model memory로 총비용에 포함한다.
```

따라서 `P << Transformer parameters`이면서 `W(n)`이 큰 구조는 가능하다. 이는 Cycle64의
`작은 Theta + sequence-local W(T)`와 일치한다. 장부 성장 자체는 자동 탈락이 아니다.

하지만 parameter 수만 비교해 전체 모델이 작다고 부르면 틀리다. 같은 품질·문맥길이에서

```text
C_RAPI(n) = bits(Theta) + bits(W(n)) + index overhead
C_TF(n)   = weight bits + KV-cache bits(n)
```

를 함께 비교해야 한다. 학습 말뭉치 장부를 읽는 구조라면 그 장부도 `C_RAPI`에 더한다.

## 정리 1 — exact reconstruction은 장부의 선형 정보량을 없애지 못한다

고정된 `Theta`에서 길이 n의 가능한 raw GLIM 사실열 집합을 `X_n`이라 하자. RAPI가

```text
D_Theta(E_Theta(x), W_n(x)) = x    for every x in X_n
```

을 만족하면 서로 다른 `x`가 같은 `W_n`으로 갈 수 없으므로 `x -> W_n`은 injective다.
따라서 최악의 경우

```text
bits(W_n) >= log2 |X_n| - O(bits(Theta)).
```

확률분포 아래 평균 무손실 부호길이도

```text
E[bits(W_n)] >= H(X_1:n | Theta)
```

이다. GLIM은 forced transition과 합법문법을 compiler로 제거할 수 있지만 문자경계에서
가역·prefix-free이므로 남은 choice 사건의 정보엔트로피를 공짜로 없애지는 못한다.
말뭉치별 예외를 `Theta`에 옮기면 하한이 사라지는 것이 아니라 parameter로 이동한다.

결론:

- RAPI의 `paired decoder`는 invented predicate의 raw grounding 증명에는 유효하다.
- 그러나 모든 occurrence 사실의 exact reconstruction을 요구하는 한 `W(n)`은 일반적으로
  문맥과 함께 증가한다.
- GLIM proper-part 반복법칙이 여러 occurrence를 생성할 때만 `Theta + W`의 총설명길이가
  literal ledger보다 줄어든다.

## 정리 2 — factorized proof는 파생 중복만 줄인다

Factorized database는 union/product의 분배법칙과 공유 subexpression으로 flat join 결과를
크게 줄일 수 있다. 최신 형식연구는 factorized representation과 고정길이 문맥자유문법의
동형성도 보였다.

- https://www.cs.ox.ac.uk/dan.olteanu/papers/os-sigrec16.pdf
- https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ICDT.2025.20

이를 RAPI에 적용하면 동일한 proof suffix, join product, decoder subtree를 DAG로 공유할 수
있다. 그러나 고유 raw occurrence leaf 자체는 다음 둘 중 하나가 아니면 남는다.

1. 작은 shared law가 leaf를 생성한다.
2. 미래의 모든 합법 query에서 필요 없다는 exact 불변량으로 삭제한다.

따라서 factorization은 좋은 공학 compiler지만 새 의미상태나 unseen relation 법칙은 아니다.
이를 별도 후보로 실행하면 exact ledger/BDD/grammar compression 실패계열의 반복이다.

## 판정 2 — decoder는 inverse next-choice query가 아니다

Cycle82의 다음 문장은 과장됐다.

```text
encoder + decoder가 predicate grounding과 inverse query를 함께 만든다.
```

정확한 역할은 다음과 같다.

```text
E: raw GLIM base fact -> latent fact의 forward grounding
D: latent fact -> 근거 base fact의 reconstruction certificate
H: latent fact -> NextChoice(...)로 끝나는 time-directed causal proof
```

현재 query를 만드는 것은 `D`가 아니라 `H`의 `NextChoice` head와 GLIM-C legal branch다.
따라서 모든 승격 predicate `p`는 다음 조건을 추가로 만족해야 한다.

```text
Head reachability:
  p가 적어도 두 문서의 두 legal site에서 유한한 proof path를 통해 NextChoice head에 도달한다.

Temporal acyclicity:
  proof edge의 최대 occurrence time이 head 방향으로 엄격히 증가해
  cycle과 무한 proof mass를 금지한다.

Argument necessity:
  p의 각 argument j에 대해 그 argument만 삭제·교환한 intervention이
  적어도 하나의 legal branch proof 또는 score를 바꾼다.

Normalized proof:
  모든 proof weight는 유한·비음수이며 legal branch 전체에서 확률질량 1이다.
```

기존 `Relational unity = variable-incidence graph connected`만으로는 부족하다. `Before`가 모든
쌍을 잇는 base relation이면 어떤 clause도 자명하게 연결될 수 있기 때문이다.

## 판정 3 — metaprogram search는 탐색기일 뿐 상태해법이 아니다

2024년 MPL은 program을 수정하는 metaprimitive로 100개 list I/O rule에서 search를 크게
줄였다. AntiUnify처럼 데이터 내부구조를 이용한 backward search는 RAPI의 clause 탐색에
참고할 수 있다.

근거: https://www.nature.com/articles/s41467-024-50966-x

그러나 논문 자체의 경계가 명확하다.

- 대상은 natural next-choice가 아니라 정답 input/output list pair다.
- 발견 가능한 object program 집합은 baseline과 같고 search bias만 바꾼다.
- 성공은 specific primitive/metaprimitive 선택에 의존한다.
- 적절한 metaprimitive가 없는 recursion 문제는 남았다.

따라서 MPL은 RAPI가 natural oracle을 통과한 뒤 clause search 비용을 줄일 후보일 뿐,
raw GLIM predicate scope, 작업장부 하한, current query를 해결하지 않는다. 새 GLIM-P 후보로
승격하지 않는다.

## 보정된 여섯 메커니즘

| 항목 | 현재 판정 | 필요한 보정 |
|---|---|---|
| State | 조건부 성립 | `Theta`, sequence-local `W(n)`, external corpus `D`를 분리 |
| Write | 성립 | raw occurrence tuple과 value를 분리하되 full-code alias 금지 |
| Compose | 조건부 성립 | fixed Theta, deduplicated LFP, time-directed finite proof 필요 |
| Read | 미완 | decoder가 아니라 `H -> NextChoice` reachability와 argument necessity 필요 |
| Credit | 종이식만 존재 | next-loss가 clause birth/delete를 계산 가능하게 만드는 알고리즘 미확인 |
| LegalOutput | 성립 | GLIM-C legal branches에서 exact normalization |

새 불변량은 그대로 유효하다.

> raw GLIM fact와 양방향 실행증명을 가진 invented relational vocabulary 및 causal law.

그러나 이것만으로 `작은 total model`, `bounded predictive state`, `natural semantic law`가
증명되지는 않는다.

## RAPI 비용·자연 oracle 갱신

기존 자연관문에 다음 비용관문을 추가한다.

```text
paired latent predicate >= 1
nonlocal proof mass >= 5%
local fixed base 대비 >= 0.05 BPC
TRUE - SHUFFLE >= 0.03 BPC
TRUE - TOKEN >= 0.03 BPC
raw-leaf necessity >= 80%

parameter economy:
  bits(Theta_RAPI) <= 0.25 * matched Transformer weight bits

total deployed memory:
  bits(Theta_RAPI) + p95 bits(W_n)
    <= matched Transformer weight bits + p95 KV-cache bits(n)

description ownership:
  DL(Theta,W,data)_TRUE
    < DL(Theta,W,data)_SHUFFLE and DL(Theta,W,data)_TOKEN

query validity:
  head reachability = 100%
  promoted arguments necessity = 100%
  proof cycle = 0
  legal mass error <= 1e-10
```

`0.25x`는 “획기적 parameter 감소”를 수치화한 연구관문일 뿐 전체효율 판정이 아니다.
전체효율은 반드시 두 번째 식으로 별도 판정한다.

## 과거 실패 환원

| 제안 | 환원 | 결정 |
|---|---|---|
| GLIM bit로 exact occurrence를 더 촘촘히 packing | LCC/exact ledger | 새 후보 아님 |
| proof forest factorization | BDD/grammar/factorized DB | compiler로만 보존 |
| raw fact 전체를 decoder로 복원 | lossless context memory | parameter와 working-memory 분리 보고 |
| query-relevant fact만 남기기 | predictive quotient | 새 natural law 없이는 닫힌 계열 |
| MPL로 RAPI clause 찾기 | anti-unification/program search | oracle 통과 전 실행 금지 |

## 최종 판정

```text
NEEDS_EVIDENCE__RAPI_PARAMETER_ECONOMY_IS_POSSIBLE_BUT_NOT_YET_A_MODEL_SIZE_OR_PREDICTION_WIN
```

사용자 가설 중 `큰 GLIM 장부 + 획기적으로 작은 parameter`는 공학적으로 가능하다. 반면
`GLIM비트이므로 장부도 자동 압축된다`는 주장은 틀리며, `total memory와 자연 예측도 이긴다`는
주장은 미확인이다.

RAPI는 paired predicate라는 비동형 기구 때문에 paper candidate로 남긴다. 다만 Read 보정,
자연 far oracle, matched description ownership, total-memory crossover가 없으므로
`READY_FOR_APPROVAL`로 올리지 않고 코드·학습·GPU를 계속 금지한다.
