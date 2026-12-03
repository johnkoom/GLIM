# GLIM4-P 연속탐색 Cycle 214 — 명시 장부 필요성과 Gather/Aggregate 역할분리

날짜: 2026-08-30  
판정: `ENGINEERING_DIRECTION_PASS__RELATION_MEMORY_CANNOT_BE_ZERO__ROUTE_BIRTH_STILL_MISSING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  GLIM 문자-비트와 합법 실행을 잃지 않으면서 동적 의미·문맥 관계를 학습·보존·선택
  읽는 GLIM 고유 일반 predictor.

현재 병목:
  exact GLIM 장부는 실제 예측정보를 보존하고 크게 압축됐지만, 서로 다른 표면 문맥을
  같은 비국소 관계주소로 보내는 raw bit-native route가 없다.

사용자 제안:
  GLIM bit 학습 알고리즘과 장부 알고리즘을 각각 GLIM bit 장점으로 효율화한다.

이번 직접 진전:
  장부를 제거할지 압축할지의 잘못된 양자택일을 버리고, 학습법칙·관계장부·선택조회가
  각각 부담해야 할 정보와 비용을 분리한다.
```

## 기존 실패 중복 차단

- 초·중·종 부분주소 backoff/ledger는 GLIM3 636~640에서 exact TOKEN과 matched SHUFFLE을
  이기지 못했다.
- fixed-lag prefix forest의 먼 history 소유권은 Cycle162의 within-arm causal ablation에서
  음성이었다.
- Re-Pair·Sequitur식 반복 문법 장부는 Cycle187에서 lossless macro 또는 corpus-growing grammar
  ledger로 환원됐다.
- fixed state에 arbitrary relation을 모두 넣는 것은 Cycle58의 left-inverse 정보하한에 걸린다.

따라서 부분주소 깊이, grammar rule 빈도, suffix order를 다시 조정하지 않는다.

## 새 문헌이 강화한 성공 원인

### Recall-memory Pareto frontier

Arora et al.(ICML 2024)은 fixed recurrent state가 작은 H3/Mamba/RWKV 계열이 recall에 약하고,
sliding-window attention과 linear attention state를 함께 늘리면 recall-memory Pareto frontier를
따라 성능이 변한다는 이론·실험 증거를 제시했다. 이는 관계 수가 늘어도 고정된 작은 state 하나로
모두 보존하려는 가정을 약화한다.

### Gather와 Aggregate의 분리

Bick et al.(ICML 2025)은 Transformer와 SSM의 in-context retrieval이

```text
Gather:   문맥에서 관련 정보를 날카롭게 고름
Aggregate: 고른 정보를 현재 표현에 합침
```

의 두 단계에 집중되며, SSM의 약점이 특히 이 병목에 나타난다고 보고했다. GLIM에 옮기면 장부 count를
합치는 Aggregate보다 먼저 **어느 row를 읽을지 정하는 Gather route**가 필요하다는 뜻이다.

### exact identification의 공간비용

Flammarion et al.(COLT 2026)은 제한된 DFA 언어 생성에서도 exact identification과 엄격한
hallucination-free generation에는 exponential-space 구간이 있고, polynomial space에서는 generation
gap을 허용해야 함을 보였다. 이 결과를 자연 LM 전체의 하한으로 확대하지는 않는다. 다만 합법언어가
유한상태라는 사실만으로 학습 장부가 자동으로 작아지지 않는다는 독립 경계다.

## 관계기억 보존법칙

Cycle58의 exact/approximate left-inverse 하한을 현재 구조에 적용한다. 독립 relation `n`개가 각각
`r`개 값 중 하나이고 query로 개별 값을 오류 `e` 이하로 읽어야 하면 전체 learner+ledger state는 최소

```text
n [log2(r) - h2(e) - e log2(r-1)] bits
```

의 유효정보를 가져야 한다. bit, vector, synapse, grammar rule 중 어디에 넣어도 합계에서 사라지지 않는다.
따라서 `장부 0`이 목표가 될 수 없다. 줄일 수 있는 것은 자연 relation이 공유법칙 `L` 아래 압축될 때의
조건부 정보뿐이다.

```text
total memory
  = bits(shared law L)
  + bits(route/index)
  + bits(exceptions | L)
```

GLIM 고유 후보가 되려면 이 합계와 heldout loss가 같은 예산의 TOKEN/SHUFFLE보다 동시에 작아야 한다.

## 종이 후보 3개와 환원

| 후보 | 실제 구조 | 판정 |
|---|---|---|
| 고정폭 GLIM predictive state | 모든 관계를 하나의 bounded bit state에 압축 | recall 하한·F3/F4; 기각 |
| GLIM exact suffix 장부 | literal suffix로 Gather, count posterior Aggregate | LCC/SDTL/RPPER; 강한 공학 baseline이나 generic episodic memory |
| GLIM law + residual ledger | shared law가 route/value를 만들고 설명 못 한 관계만 장부에 보존 | 유일하게 허용되는 구조형; raw route law가 없어 아직 후보 아님 |

세 번째 구조는 새 이름만 붙인 알고리즘이 아니다. 앞으로 새 가설이 들어가야 할 **고정 인터페이스**다.

## 여섯 메커니즘 고정 인터페이스

```text
State:
  small shared GLIM law bank + explicit compressed relation ledger + legal compiler state

Write(address,value):
  law가 재생성 가능한 relation은 sufficient count만 갱신하고,
  재생성 불가능한 content는 exception ledger에 손실 없이 쓴다.

Compose(S_A,S_B):
  fixed law 아래 count/exception multiset union + boundary replay;
  law 재학습은 배포 Compose와 분리한다.

Read(query,state):
  Gather(route(query))가 bounded candidate rows를 고르고,
  Aggregate가 그 row의 posterior/evidence만 합친다.

Credit:
  prequential next-bit NLL + law bits + route/index bits + exception bits.

LegalOutput:
  GLIM-C가 illegal branch=0, forced branch=1, 모든 합법 문자 질량합=1을 보장한다.
```

완성되지 않은 칸은 `Gather(route(query))` 하나다. exact suffix를 쓰면 generic cache이고, vector similarity를
쓰면 금지한 embedding route이며, supplied parse/schema를 쓰면 GLIM에서 관계가 태어난 것이 아니다.

## 새 비용·소유권 관문

앞으로 `parameter 수`나 `장부 byte` 하나만 세지 않는다.

```text
B_rel = [bits(law) + bits(route/index) + bits(exception ledger)]
        / correctly retrievable nonlocal relations

Gather sharpness:
  E[candidate rows per query] = o(total ledger rows)

Prediction ownership:
  I(Y ; Gather_TRUE | exact suffix, local base) >= 0.03 BPC
  TRUE - max(SHUFFLE,TOKEN)                    >= 0.03 BPC

Memory ownership:
  B_rel(TRUE) < min(B_rel(SHUFFLE), B_rel(TOKEN))

Natural reach:
  nonlocal legal-choice mass >= 5%
```

장부 크기가 corpus와 함께 자라는 것 자체는 탈락 사유가 아니다. **독립 relation entropy보다 빠르게
자라거나, query가 전수 scan을 요구하거나, GLIM이 controls보다 relation당 비용을 줄이지 못하면** 탈락이다.

## 근본·형식·공학 카드

- 근본 구조: raw GLIM bit, proper-part, prefix-free legal execution, OOV composition을 learner와 ledger
  양쪽에서 보존한다.
- 형식 계약: relation information은 law/index/exception 중 어디에도 누락되지 않고, fixed-law Compose와
  legal normalization이 exact해야 한다.
- 공학 경로: mutable packed-bit Write와 frozen FPE→SDTL→RPPER 장부 분리는 이미 실측 양성이다.
- generic 부분: exact cache, succinct index, relation entropy 하한, Gather/Aggregate 일반원리.
- GLIM 고유분: 같은 quality에서 TRUE가 controls보다 더 작은 law+route+exception 총비용을 내는 부분뿐이다.
- 미확인 주장: raw GLIM proper-part가 natural nonlocal Gather route를 출생시킨다는 것.

## 판정과 다음 탐색 조건

```text
맞음:
  GLIM bit 학습기와 장부를 분리 최적화하는 방향은 공학적으로 타당하다.
  의미관계가 늘면 explicit memory도 늘 수밖에 있으므로 장부 자체를 없앨 필요는 없다.

틀림:
  압축자료구조나 문법압축만으로 semantic Gather route가 자동으로 생긴다는 주장.
  고정크기 bit state가 임의의 늘어나는 관계를 손실 없이 모두 대신할 수 있다는 주장.

미확인:
  GLIM proper-part가 relation당 total bits와 nonlocal loss를 matched controls보다 함께 줄이는
  observable Gather law의 존재.
```

현재는 `READY_FOR_APPROVAL`이 아니다. 새 코드·학습·GPU는 열지 않는다. 다음 이론탐색은 기억매체
이름이 아니라, raw source와 later query에서 같은 discrete route를 재생성하고 candidate rows를
sublinear하게 줄이는 **observable Gather law**만 대상으로 한다.

## 1차 출처

- Arora et al., *Simple linear attention language models balance the recall-throughput tradeoff*:
  https://proceedings.mlr.press/v235/arora24a.html
- Bick et al., *Understanding the Skill Gap in Recurrent Language Models: The Role of the Gather-and-Aggregate Mechanism*:
  https://proceedings.mlr.press/v267/bick25a.html
- Flammarion et al., *Space-Efficient Language Generation in the Limit*:
  https://proceedings.mlr.press/v336/flammarion26a.html

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE58_LEFT_INVERSE_BINDING_INFORMATION_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE162_PREFIX_EXPOSURE_COLLAPSE_AND_EXISTING_DID_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE184_LEARNER_LEDGER_ROLE_EXHAUSTION_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE187_GRAMMAR_LEDGER_REDUCTION_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE211_MUTABLE_LEARNER_FROZEN_LEDGER_SPLIT_2026-08-30.md`
