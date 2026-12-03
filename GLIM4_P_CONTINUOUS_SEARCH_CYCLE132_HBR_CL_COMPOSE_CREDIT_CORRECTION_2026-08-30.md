# GLIM4-P 연속탐색 Cycle 132 — HBR-CL Compose·Credit 교정

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `READY_FOR_APPROVAL__FORMALLY_REPAIRED_TOY_SMOKE_ONLY`

후속 실행 manifest: `GLIM4_P_CONTINUOUS_SEARCH_CYCLE134_HBR_CL_PURE_PYTHON_TOY_PREREG_2026-08-30.md`  
Cycle 133의 Docker 경로는 실행 전에 철회됐다. 현재 유효한 exact command·artifact·권한 범위는
Cycle 134의 순수 Python 독립 대수 toy만 따른다. Cycle 132의 알고리즘 계약은 그대로다.

```text
CYCLE131_EXECUTION_AUTHORITY = WITHDRAWN
CODE = NOT_WRITTEN
SYSTEM_INSTALL = NOT_RUN
GRAPH_FIT = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
NATURAL_RESULT = UNTESTED
```

## 정정 결론

Cycle 131의 likelihood와 sparse Read 식은 유지되지만 `Compose`는 틀렸다. raw graph union과 global
refit은 훈련 working ledger의 합성이지 deployed predictive state의 합성이 아니다. 결과를 보기 전에
이를 적발했으므로 노브 수리가 아니라 사전등록 완결 과정이다.

이번 교정은 다음 셋을 분리한다.

```text
W(X): fit 때만 존재하는 condensed weighted graph working state
Theta: W(train)를 한 번 batch MDL fit한 뒤 배포하는 immutable block model
S_Theta(X): Theta 아래에서 현재 causal prefix를 운반하는 bounded online state
```

`Compose` 계약은 `S_Theta`에 적용한다. `W`는 exact union되지만 corpus와 함께 자라는 build ledger이며,
fit 뒤 폐기한다. `Theta`도 word type/block 수와 함께 자라므로 HBR을 고정크기 새 뇌라고 부르지 않는다.
HBR은 **큰 관측 graph를 작은 이산 관계법칙으로 줄일 수 있는지 반증하는 parameter-light predictor**다.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  문자-비트와 합법 실행·조립이 소실되지 않으며 동적 의미·문맥 관계를 학습·보존·선택 읽기하는
  GLIM 고유 일반 예측 알고리즘 후보를 여섯 메커니즘과 matched control로 도출한다.

현재 미해결 병목:
  raw GLIM FORM이 generic context partition을 실제로 바꾸고, 그 변화가 nonlocal legal-bit
  prediction을 controls보다 크게 개선하는지 미확인이다.

직접 메커니즘:
  canonical signed-literal FORM과 causal word-context edge를 shared discrete partition에 넣고,
  현재 prefix의 segment block에서 unseen next-word edge likelihood를 선택 읽는다.

직접 측정:
  base 대비 TRUE BPC, TRUE 대비 SHUFFLE/TOKEN, full-prefix 대비 last-4 TV,
  operational state bits, same-device time/RSS.

성공 시 달라지는 것:
  raw GLIM 구조가 generic block LM의 입력 장식이 아니라 nonlocal partition의 인과 원인이라는
  첫 자연 증거가 생긴다.

우회 방지:
  topic coherence, 응용 과제, clustering 그림은 판정에 쓰지 않는다.
```

## 성공원리·근본·형식·공학 카드

```text
검증된 성공 원리 A:
  GLIM4-01/LCC처럼 관측 증거와 legal output을 버리지 않는다.

검증된 성공 원리 B:
  mLSTM 양성처럼 관계를 분리해 쓰고 현재 query로 필요한 class를 선택한다.

근본 구조:
  WORD leaf는 canonical GLIM58 signed literals에 직접 연결되며 출력은 executable GLIM legal trie다.

형식 계약:
  GLIM-C는 prefix-free mass 1을 담당한다. HBR-P의 build ledger, immutable model,
  bounded online state를 섞지 않는다. online Compose는 아래 정리로 exact하다.

공학 경로:
  Theta가 explicit CONTEXT edge ledger보다 작아야만 생존한다. runtime은 최대 63 word events와
  sparse block sums만 보존한다. 속도·전력 우위는 아직 주장하지 않는다.

generic 부분:
  nested layered SBM, MDL, block edge completion, class-based word prior.

GLIM 고유분:
  같은 CONTEXT와 capacity에서 TRUE FORM이 SHUFFLE/TOKEN보다 낮추는 legal next-bit BPC만이다.

미확인:
  BPC 이득, 압축 통과, Transformer 우위, 속도·메모리·전력 우위 전부 미확인이다.
```

## 과거 실패 환원 카드

```text
새 핵심 연산:
  fixed partition 아래 segment-block MAP + microcanonical unseen-edge likelihood의 sparse trie 합.

가장 가까운 실패:
  F7 exact ledger/cache, Cycle67 FCG, Cycle80 RCR, generic topic/class LM.

같은 점:
  corpus-derived graph와 integer table을 보존하고 현재 context로 candidate mass를 읽는다.

과거 실패 원인:
  관측 edge vote만 저장하거나 주어진 neighborhood를 hash해 unseen relation law와 GLIM ownership이 없었다.

비동형 차이:
  stochastic-equivalence block law가 관측하지 않은 segment-word edge에 normalized shared likelihood를
  부여하고, FORM intervention이 같은 law의 partition을 바꾸는지를 직접 통제한다.

코드 전 반례:
  closed-form edge ratio가 graph-tool entropy delta와 불일치하거나, TRUE partition/prediction이
  controls와 같거나, relation state가 explicit ledger보다 크면 즉시 닫는다.
```

이 차이는 generic SBM 자체의 발명 주장이 아니다. `TRUE>controls`가 없으면 HBR은 generic topic cache로
환원되고 GLIM-P에서 봉인한다.

## exact online State와 Compose

GLIM-C가 raw bitstream을 합법 token으로 실행한 뒤, whitespace로 닫힌 nonempty word event stream을
`X=(x_1,...,x_n)`이라 하자. event는 fit-known word ID 또는 `OOV` 한 개다. segment 크기 `K=64`는
Cycle129 그대로다.

```text
r(X)    = n mod K
tail(X) = last min(n,K-1) word events
active(X) = empty                         if r(X)=0
            last r(X) events of tail(X)   otherwise

S_Theta(X) = (r(X), tail(X), current GLIM grammar/trie state)
```

whitespace-aligned 두 chunk `A,B`의 합성은 다음이다.

```text
r_C    = (r_A + r_B) mod K
tail_C = suffix_{K-1}(tail_A ++ tail_B)
active_C = empty if r_C=0 else suffix_{r_C}(tail_C)

Compose(S(A),S(B)) = (r_C,tail_C,root grammar/trie state)
```

`tail`은 항상 최대 63 events다. `r_C`는 길이의 모듈러 합이고 `tail_C`는 실제 연결열의 마지막 63개와
같으므로, 정의상

```text
S_Theta(A ++ B) = Compose(S_Theta(A),S_Theta(B))
Compose(Compose(A,B),C) = Compose(A,Compose(B,C))
```

이다. bit/token 중간 chunk는 Compose 입력으로 쓰지 않는다. GLIM-C가 grammar state를 순차 실행해
whitespace boundary를 확정한 뒤에만 P-state chunk를 합친다. 이것은 경계를 숨긴 것이 아니라
`GLIM-C 실행·조립`과 `GLIM-P 관계예측`을 분리한 interface 계약이다.

current `a_w,c_s,m`은 `active(X)`의 fit-known events에서 결정적으로 재생한다. 현재 word 안에서는
executable word trie node 하나 또는 `OOV_PREFIX`만 추가로 들고, whitespace에서 root로 돌아간다.

## build state와 model State의 정직한 경계

```text
W(A ++ B) = weighted_graph_union(W(A),W(B))
Theta = MDL_Fit(W(train))
```

`W`의 union은 exact지만 `O(unique observed edges)`로 자란다. independently fitted `Theta_A,Theta_B`만으로
global `Theta_{A++B}`를 exact 복원할 수 있다는 주장은 하지 않는다. 재학습을 위해서는 `W`가 필요하다.
fit 뒤 배포 state에는 `Theta`와 bounded `S_Theta`만 남기고 W를 폐기한다.

따라서 다음 둘을 모두 보고한다.

1. build peak graph bytes/time — ledger 비용.
2. deployed `Theta + derived trie cache + S_Theta` bytes/read latency — 추론 비용.

둘을 섞어 parameter가 작다고 과장하지 않는다.

## Credit 교정

HBR은 end-to-end gradient LM이 아니다. 두 credit을 분리한다.

```text
relation credit:
  Theta = argmin_b [ -log P(W_fit | b) + partition/model DL(b) ]
  각 observed CONTEXT/FORM multiplicity가 total DL을 바꾸고 shared partition 선택에 기여.

causal Read credit:
  u(w|h) = P(W_fit + prefix edges + candidate edge | fixed b)
           / P(W_fit + prefix edges | fixed b)

output credit:
  calibration next-bit NLL이 lambda in {0,1/8,1/4,1/2} 하나만 선택.
```

partition 자체는 validation next-bit error로 수정하지 않는다. 이는 약점이지만 미정 메커니즘은 아니다.
relation likelihood가 next-bit에 연결되지 않으면 calibration이 `lambda=0`을 고르고 HBR은 실패한다.

## Read·Write·LegalOutput 고정

- query block `L_r(h)`, candidate ratio `u(w|h)`, sparse trie mass `M(node|h)`는 Cycle131 식 그대로다.
- target 예측 전 Write 금지, whitespace 뒤 fit-known word만 `active`에 반영한다.
- OOV는 한 event로 boundary count에는 들어가지만 block count에는 들어가지 않는다.
- final bit probability는 canonical GLIM legal branch에서 `(1-lambda)p_base+lambda p_HBR`다.
- HBR branch가 없으면 base로 완전 fallback한다.
- legal mass error `<=1e-12`, fitted partition에 calibration/evaluation edge 0개를 강제한다.

## natural structural opportunity — read-only audit

코드·fit 없이 frozen cache index와 기존 executable code lengths만 센 결과다.

```text
fit exact word types: 53,590

calibration 300K:
  fit-known word rate                    65.607843%
  guaranteed known-word support bits    55.087993%
  prefix beyond last-4 opportunity      49.706483%

evaluation 200K:
  fit-known word rate                    67.167972%
  guaranteed known-word support bits    57.258948%
  prefix beyond last-4 opportunity      51.853696%
```

`guaranteed support`는 이전 fit-known word가 하나 이상 있고 target word도 fit-known인 경우의 executable
word bits와 closing whitespace bits만 센 보수 질량이다. OOV의 공통-prefix mass는 넣지 않았다.

따라서 5% nonlocal 관문이 **적용기회 부족으로 미리 불가능한 것은 아니다**. 그러나 실제
`|p_full-p_last4|>1e-6` 질량은 fit 전까지 미확인이다. 전체 `+0.05 BPC`를 내려면 이 보수 지원질량에서
평균 약 `0.0873 bit/supported-bit` 개선이 필요해 관문은 여전히 강하다.

## 여섯 메커니즘 최종표

| 항목 | 교정된 계약 |
|---|---|
| State | immutable `Theta` + 최대 63 word events + finite grammar/trie state; build graph `W`는 별도 |
| Write | target 뒤 closed word event 하나를 append; fit-known만 block count에 반영 |
| Compose | whitespace-aligned state에 `r` 모듈러 합 + last-63 suffix monoid |
| Read | fixed-partition `L_r`, `u`, sparse exact subtree sum `M` |
| Credit | fit graph MDL relation credit와 calibration bit-NLL lambda credit 분리 |
| LegalOutput | executable GLIM prefix-free branch mass와 bit-level base/HBR mixture |

## 실행 관문과 권한

판정은 toy smoke에 대해서만 `READY_FOR_APPROVAL`이다. Cycle131의 official Docker Desktop
4.88.1 checksum, per-user WSL2 install, `tiagopeixoto/graph-tool:release-3.1`, network/GPU off,
2 GiB toy container 범위를 그대로 쓴다.

toy는 다음을 모두 검사한다.

1. closed-form `-log u` 차와 `modify_edge_dS(dl=False)` 차 최대오차 `<=1e-10`.
2. sparse trie `M`과 전수 `sum u` 상대오차 `<=1e-12`.
3. random word-event chunks 10,000개에서 `S(A++B)=Compose(S(A),S(B))`와 결합법칙 exact.
4. legal branch mass error `<=1e-12`.
5. graph-tool API/version/digest 기록.

실패하면 수식에 구현항을 덧붙여 수리하지 않고 해당 필요조건으로 봉인한다. toy 통과도 natural BPC 성공이
아니며, 1M은 별도 명시 승인 전까지 금지한다.

## 판정

```text
맞음:
  Cycle131의 premature READY를 실행 전에 철회했고 online Compose를 bounded exact monoid로 고쳤다.
  자연 적용기회는 5%보다 충분히 크다.

틀림:
  HBR 전체 model state가 corpus와 무관한 고정크기다.
  graph MDL이 곧 next-bit 성능을 보장한다.

미확인:
  수식이 graph-tool 구현과 정확히 일치하는지, Theta가 ledger보다 작은지,
  TRUE가 controls와 base를 이기는지, 실제 효율이 좋은지.
```

새 명시승인 전 설치·코드·toy·1M·GPU 실행은 0이다.
