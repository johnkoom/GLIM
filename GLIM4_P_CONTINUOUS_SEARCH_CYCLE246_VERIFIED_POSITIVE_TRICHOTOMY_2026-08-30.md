# GLIM4-P 연속탐색 Cycle 246 — 검증 양성 삼분법과 제4 증거조건

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__VERIFIED_GLIM_POSITIVES_ARE_OUTPUT_OR_LITERAL_ROUTE_OR_LOCAL_STRUCTURE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
GLIM_P_READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  GLIM 문자-비트와 합법 실행·조립을 끝까지 보존하면서 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 predictor를 만든다.

현재 병목:
  output candidate의 GLIM component는 주어지지만, raw history의 source occurrence와
  later query를 같은 relation address로 보내는 관측법칙이 없다.

이번 감사:
  과거 자연실험의 큰 TRUE-control 양성과 최신 문헌을 다시 전수 선별해, 기존 성공원인
  두 개 이상을 결합한 비반복 route 후보가 실제로 남는지 판정한다.
```

## 검증된 양성의 세 종류

### 1. output-side 조립·꼬리·OOV

- MTT: known output candidate의 `C -> J|C -> T|C,J` 조건곱에서 TRUE ownership 약
  `+0.03~0.04 BPC`.
- ICPF: OOV 입력 뒤 known-character 예측에서 TRUE가 TOKEN/SHUFFLE보다
  `+0.06241/+0.05467 BPC`.
- MSETH: 빈도상위 exact head를 보존하고 tail만 triadic factorization해
  utility `+0.18910`, ownership `+0.08234/+0.05273 BPC`.

공통 성공원인은 output candidate와 그 C/J/T component가 이미 열거된 상태에서 lexical head를
보존하고 불확실한 꼬리만 구조공유한 것이다. 이는 강한 `LegalOutput` 양성이지만 unknown past
occurrence의 inverse Read는 아니다.

### 2. literal route의 exact 장부

- LCC 100M 자체는 matched SHUFFLE/TOKEN보다 `+0.085248/+0.107285 BPC` 좋았다.
- SDTL/RPPER는 동일 suffix-count prediction을 보존하며 100M 장부를 78.16MB까지 줄였다.

공통 성공원인은 current last-64 raw bits가 Write와 Read에서 같은 exact key라는 점이다. 동적 예측정보와
GLIM bit lineage는 보존하지만, 표면이 다른 두 history를 같은 의미 route로 보내지 않는다.

### 3. local component structure

- CEPS: choice program TRUE-SHUFFLE `+0.061624 BPC`였지만 flat보다 `0.171282`, order64보다
  `0.421379 BPC` 나빴다.
- GACTM: TRUE가 SHUFFLE/TOKEN보다 `+0.183819/+0.127674 BPC`였지만 token bigram보다
  `0.681623 BPC` 나빴다.
- DHBA: TRUE ownership은 컸지만 persistence 제거가 `0.065974 BPC` 더 좋았고 order64보다
  `3.331580 BPC` 나빴다.

공통 사실은 canonical component가 국소 조립·형태 통계를 더 작게 표현한다는 것이다. 그러나 lexical
joint 또는 현재 query에 맞는 과거 선택을 버리면 절대 예측성능이 붕괴한다.

## 양성처럼 보였지만 새 relation learner가 아닌 것

- SLL은 구조학습기+exact 장부 결합 형식은 통과했지만 TRUE에서 장부 weight가 전 support bin `1.0`,
  parent 대비 이득 `0`이었다.
- HCPI relation module의 TRUE unique margin은 SHUFFLE `+0.004244`, TOKEN `+0.024186 BPC`였다.
- reusable relation-law canonical ownership은 `+0.002122 choice-BPC`였다.
- CELC는 먼 과거 값을 실제로 운반했지만 calibration이 세 arm 모두 latch weight `0`을 선택했다.

따라서 `구조 보유`, `기억 운반`, `장부 결합`, `큰 TRUE 전체격차`를 nonlocal selective Read 성공으로
합산하면 틀리다.

## 이번에 검토한 다섯 탈출안

| 탈출안 | 환원 | 판정 |
|---|---|---|
| group-testing/finite-field sparse cause | syndrome·IBLT·counterfactual feature selection | 주소가 주어진 후보의 열거비용만 줄임 |
| minimal Boolean circuit/BDD | suffix ledger distillation 또는 finite quotient | 새 source-query 정보원 없음 |
| raw boundary reward chunk induction | boundary label로 local chunk/grammar 학습 | constituent content relation·inverse query 없음 |
| choice-event history ledger | grammar-state×branch-history CTW/GACTM | depth 변경만 남음 |
| C/J/T three-view latent law | finite type factorization | aligned relation site와 occurrence route가 선행 필요 |

2024 usage-based grammar induction도 raw word stream과 짧은 sequence memory를 썼지만 reward는 별도 Boolean
sentence-boundary sequence였고 artificial language의 segmentation이 대상이며 natural semantic relation은
모델링하지 않았다.

- https://direct.mit.edu/coli/article/50/4/1375/123787/Usage-based-Grammar-Induction-from-Minimal

2025 joint bootstrapping 양성은 syntax와 semantics를 동시에 학습했지만 실제 정보원은 visually-grounded
neural model과 추가 modality였다. raw text-only GLIM relation oracle의 증거가 아니다.

- https://www.sciencedirect.com/science/article/pii/S0749596X25000658

## DHBA 핵심 미실험 주장 재감사

DHBA 구현이 monotone OR로 퇴화한 것은 맞다. 그러나 원래 의도대로 mismatch로 path를 소멸시키는 판도
자동 후보가 되지 않는다.

```text
fixed literal path family     -> NFA/context automaton
corpus에서 path 계속 추가     -> Aho-Corasick/variable-order context graph ledger
path가 arbitrary content 운반 -> register/value ledger
path별 weight 경쟁            -> sparse WFA/HMM predictive state
```

즉 구현 실패가 새 실행권은 아니다. 비단조 소멸은 state 포화를 막지만 source와 later query가 같은 content
relation이라는 관측근거를 추가하지 않는다.

## 제4 양성의 필수조건

READY 후보에는 앞의 세 종류와 다른 양성이 하나 필요하다.

```text
two-sided observable relation event:
  target을 보기 전에 source와 query 양쪽에서 계산 가능

occurrence content binding:
  finite grammar type가 아니라 여러 동시 occurrence의 arbitrary value를 구별

predictive elimination:
  future evidence가 틀린 source-query 가설을 실제로 소멸

bounded Gather:
  expected candidate rows = o(total ledger rows)

GLIM ownership:
  natural nonlocal mass >= 5%
  incremental TRUE - best(SHUFFLE,TOKEN) >= 0.03 BPC
  law + route + exception total bits도 TRUE가 더 작음
```

이 중 하나라도 없으면 output decoder, exact cache, local grammar, register ledger 또는 predictive latent의
조합이다.

## 여섯 메커니즘 현재 상태

| 메커니즘 | 확보 | 미해결 |
|---|---|---|
| State | GLIM-C state + exact suffix ledger + output factor law | nonlocal occurrence relation state |
| Write | exact literal context count | learned shared relation address/value |
| Compose | count union, SDTL rebuild, legal compiler | relation order와 binding을 보존하는 sublinear summary |
| Read | exact suffix read, known candidate scoring | two-sided query-selected occurrence read |
| Credit | next-bit NLL, output component credit | source-query pair의 identifiable delayed credit |
| LegalOutput | exact prefix-free normalization | 통과 완료, 병목 아님 |

## 근본·형식·공학 판정

```text
근본 구조:
  GLIM은 legal execution, proper-part sharing, OOV/tail composition과 exact bit suffix를 실제로 제공한다.

형식 계약:
  arbitrary relation value를 선택 읽으면 law/index/exception 어디엔가 그 정보량이 남아야 한다.
  fixed-law count Compose와 LegalOutput은 이미 닫혔다.

공학 경로:
  학습기와 succinct ledger 분리는 유효하고 SDTL/RPPER로 실측됐다.
  새 law는 전수 scan을 줄이면서 total bits도 controls보다 줄여야 한다.

generic 부분:
  sparse sketch, Boolean circuit, NFA/WFA, grammar induction, latent three-view factor.

GLIM 고유분:
  matched controls보다 작은 output tail law와 exact suffix loss는 확인됐다.
  nonlocal relation Gather ownership은 아직 없다.

미확인 주장:
  위 제4 양성 조건을 만족하는 raw GLIM relation event가 자연언어에 존재한다.
```

## 판정

새 `READY_FOR_APPROVAL` 후보는 없다. 이번 주기의 결론은 단순 상태보고가 아니라, 과거 큰 수치의 잘못된
합산 가능성을 제거하고 필요한 새 증거를 **제4 양성**으로 한정한 것이다. 코드·학습·CPU/GPU는 열지 않는다.
활성 GOAL은 종료하지 않고, 다음 문헌·수학·자연자료 감사는 두-sided occurrence content relation을 실제로
관측하게 하는 비동형 정보원에만 허용한다.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE175_FORWARD_CANDIDATE_SCORING_VS_INVERSE_RELATION_READ_ASYMMETRY_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE178_EXISTING_POSITIVE_RESULT_REAUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE183_SLL_CAUSAL_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE198_POST_SDTL_PREDICTIVE_FRONTIER_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE229_FORCED_BRANCH_LEDGER_ELIMINATION_BLOCK_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE234_THREE_VIEW_DISCRETE_LAW_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE245_COMPONENT_ORACLE_ASYMMETRY_2026-08-30.md`
