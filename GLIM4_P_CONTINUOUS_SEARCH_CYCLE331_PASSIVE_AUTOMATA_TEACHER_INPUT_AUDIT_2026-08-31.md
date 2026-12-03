# GLIM4-P 연속 탐색 Cycle 331

- 날짜: 2026-08-31
- 범위: 교사 없는 raw GLIM 주소·질의 생성기의 최신 이산 오토마타 감사
- 새 코드: 0
- 학습: 0
- CPU/GPU 실험: 0
- 현재 연속 blocker 감사: `2 / 3`

## 1. 활성 GOAL과 잠금

```text
목표:
  한글 글자의 초성·중성·종성 및 합법 조립 선택이 가역적으로 비트화된
  canonical GLIM을 끝까지 인과적으로 사용하면서, 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽기하는 일반 예측기관을 찾는다.

반드시 지킬 것:
  State/Write/Compose/Read/Credit/LegalOutput,
  TRUE/SHUFFLE/TOKEN 귀속, 자연 비국소 질량, 총 저장·시간 비용.

하면 안 되는 것:
  HCTW 수리·재실행, 압축 자기색인 반복, supplied parser/schema/teacher,
  fixed register·counter·automaton을 새 의미기관으로 재명명.

이번에 허가된 범위:
  최신 1차 문헌 3계열의 비실행 환원 감사와 단일 사전판정.
```

GOAL의 미해결 병목은 다음 함수다.

```text
raw GLIM prefix + ordinary next-choice observations
  -> source와 later query가 공유할 relation address의 생성
  -> 여러 저장 row 중 하나의 query-selective Read
```

## 2. 선행 경로 폐쇄

압축 원문·자기색인은 새 후보가 아니다.

- Cycle37이 RLBWT/LZ/string-attractor/self-index를 exact history ledger로 환원했다.
- Cycle306과 SDTL 100M은 저장 양성을 실제 확인했다: 기존 `504.18MB` 장부를 exact `78.16MB`로 줄였다.
- 그러나 TRUE topology는 matched SHUFFLE/TOKEN보다 작지 않았고, literal pattern lookup은 semantic query를 만들지 못했다.

따라서 이번에는 저장 용기가 아니라 passive raw sample에서 **state predicate, memory address, query가 함께 태어나는가**만 본다.

## 3. 후보 A — SAI passive symbolic automaton

1차 근거: [Passive Learning of Symbolic Automata over Monotonic Algebras](https://arxiv.org/abs/2606.06050)

SAI는 positive/negative word sample에서 RPNI식 state merge와 predicate split을 함께 수행한다. 다만 transition predicate의 가설공간은 미리 주어진 monotonic algebra의 interval `a <= x < b`다.

| 계약 | 감사 |
|---|---|
| State | finite symbolic-automaton state와 interval transition bank |
| Write | labeled sample의 모순을 없애도록 state/predicate를 split·merge |
| Compose | 학습 후 transition function composition은 정확 |
| Read | 현재 concrete symbol이 속한 interval transition을 선택 |
| Credit | positive/negative consistency와 characteristic sample; autoregressive log-loss가 아님 |
| LegalOutput | GLIM-C와 교차 가능하지만 논문이 제공하지는 않음 |

### GLIM 환원

canonical C/J/T prefix나 choice-state를 interval/predicate 원자로 공급할 수는 있다. 그러나 이는 GLIM-C의 **주어진 문자 분할**이다. SAI가 배우는 것은 그 분할 위의 finite acceptance state이며, 과거 occurrence의 address-value를 쓰거나 later semantic query를 생성하지 않는다.

next-choice label로 바꿔도 state algebra는 RPNI/ALERGIA/PDFA/predictive quotient다. state를 크게 열면 prefix/context trie, 작게 유지하면 여러 relation을 같은 finite state에 합친다. 숫자 interval은 한글 의미관계가 아니라 supplied ordering이다.

**판정:** `BLOCKED_REPEAT__SYMBOLIC_PREDICATE_SPLIT_IS_LABELED_FINITE_STATE_QUOTIENT`

## 4. 후보 B — OPNI passive one-counter automaton

1차 근거: [Scalable Learning of One-Counter Automata via State-Merging Algorithms](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.FSTTCS.2025.35)

OPNI는 deterministic real-time one-counter automaton을 passive하게 합성한다. 하지만 입력은 positive/negative words뿐 아니라 **모든 표본 prefix의 counter effect/value**까지 포함한다.

| 계약 | 감사 |
|---|---|
| State | finite control + integer counter |
| Write | 각 symbol의 supplied `-1/0/+1` counter effect |
| Compose | segment의 control transition, net effect, minimum prefix를 합성 가능 |
| Read | 현재 control state와 zero/nonzero counter 분기 |
| Credit | acceptance consistency; counter semantics는 학습대상이 아니라 입력 |
| LegalOutput | 별도 GLIM-C가 필요 |

### GLIM 환원

GLIM character program depth와 합법 choice는 counter 없이도 240-state compiler가 이미 정확히 처리한다. 이를 counter로 옮겨도 일반 의미 memory가 아니다. 종성·phase를 자연 PUSH/POP으로 쓴 GAST는 적용질량 `0.027%`, gain `-0.000016 BPC`, underflow `207,905`로 봉인됐다.

counter action을 corpus에서 다시 찾으려면 어떤 사건이 call/return인지 정답이 필요하다. 그 표지를 raw glyph에 고정하면 GAST 반복이고, latent하게 열면 grammar/program search다. 하나의 counter는 여러 독립 address-value 관계도 저장하지 못한다.

**판정:** `BLOCKED_REPEAT__COUNTER_EFFECT_IS_SUPPLIED_AND_GAST_STATE_CANNOT_BIND_VALUES`

## 5. 후보 C — passively learned register/data automaton

1차 근거:

- [Passive Learning of Regular Data Languages in Polynomial Time and Data](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.CONCUR.2024.10)
- [Register Automata with Permutations](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.MFCS.2025.14)

data/register automaton은 infinite data alphabet의 equality·freshness를 finite control과 registers로 다룬다. passive learner는 positive/negative characteristic sample이 주어지면 regular data language를 식별할 수 있다. pDRA는 register permutation으로 같은 binding 구조의 이름 순서를 정규화한다.

| 계약 | 감사 |
|---|---|
| State | finite control + `K` registers containing supplied data values |
| Write | fresh datum을 선택된 register에 저장 |
| Compose | register permutation과 boundary identity correspondence가 있을 때 가능 |
| Read | 현재 datum과 register의 exact equality/freshness test |
| Credit | labeled language consistency; 어느 자연 span이 datum인지 학습하지 않음 |
| LegalOutput | GLIM-C와 별도 결합 가능 |

### GLIM 환원

raw GLIM word·character를 datum으로 쓰면 exact surface 반복은 읽을 수 있다. 그러나 query datum이 현재 입력에 이미 나타나야 하며, 이는 literal cache와 같다. full GLIM equality는 TOKEN ID로 정확히 모사된다. proper-part equality는 local morphology를 공유하지만 어느 occurrence가 같은 entity/relation인지 정하지 않는다.

`K` registers는 동시에 `K`개 identity만 보존한다. 자연 관계 수에 맞춰 `K`를 키우면 register ledger가 되고, 고정하면 퇴거·충돌이 생긴다. segment Compose도 양쪽 register datum의 동일성 대응표를 요구한다. 이는 Cycle94·319·328의 nominal/register/set-memory와 같은 불변량이다.

**판정:** `BLOCKED_REPEAT__REGISTER_LEARNING_ASSUMES_DATA_IDENTITY_AND_BOUNDED_MEMORY`

## 6. 한글 글자 구조·형식·공학 카드

```text
원래 한글 글자 사건:
  초성·중성·종성 및 합법 choice를 가진 prefix-free canonical program.

실제로 쓸 수 있는 구조:
  GLIM-C legal transition, character boundary, proper-part morphology predicate.

이번 세 학습법이 추가하는 것:
  labeled finite-state merge/split, supplied counter effect, supplied datum equality.

한글 구조 때문에만 가능한 새 Write/Compose/Read:
  없음. legal/morphology predicate를 공급할 뿐 비국소 relation address를 만들지 않음.

형식 계약:
  학습이 끝난 finite transition·counter·register 실행은 정확할 수 있음.
  raw text에서 semantic address/query를 식별한다는 계약은 없음.

공학 경로:
  작은 target automaton이 미리 존재하면 compact할 수 있음.
  자연어에서 state/register 수와 characteristic sample 크기의 작은 상한이 없음.

TRUE가 SHUFFLE/TOKEN을 이겨야 하는 이유:
  proper-part predicate가 nonlocal relation class를 더 작게 만든다는 별도 자연 증거가 필요하지만 현재 0.
```

## 7. 세 후보 비교

| 계열 | 실제 양성 | 미리 공급되는 핵심 | raw address birth | selective relation Read | 환원 |
|---|---|---|---:|---:|---|
| SAI | predicate까지 split하는 passive state learning | +/- labels, interval algebra | 아니오 | finite transition만 | predictive quotient |
| OPNI | one-counter machine passive synthesis | +/- labels, prefix counter values | 아니오 | zero/nonzero만 | GAST/counter |
| DRA/pDRA | equality·freshness binding과 passive identification | datum identity, +/- characteristic sample | supplied | exact same datum만 | register/ledger |

세 방법은 “교사 없음”을 active query 없음의 뜻으로 쓴다. ordinary autoregressive raw string만으로 semantic datum, counter action, positive/negative language와 relation query를 동시에 발명한다는 뜻은 아니다.

## 8. 단일 판정

`NO_NEW_HYPOTHESIS__PASSIVE_AUTOMATA_REQUIRE_LABELED_LANGUAGE_COUNTER_EFFECT_OR_SUPPLIED_DATA_EQUALITY_AND_DO_NOT_BIRTH_RAW_GLIM_RELATION_QUERY`

- 살아남은 새 후보: `0`
- 코드·학습·CPU/GPU: `0`
- HCTW 재개와 10M·50M·100M 승격: `금지 유지`
- Transformer 비교: `비교할 통과 predictor가 없어 보류`

이번에 새로 확인한 양성은 **finite target algebra와 필요한 관측 label이 주어지면 이산 state·predicate·counter·register를 passive하게 배울 수 있다**는 점이다. 그러나 현재 GLIM-P에서 빠진 것은 바로 그 target algebra의 raw relation address와 query를 ordinary next-choice evidence에서 식별하는 연산이다.

다음 재개 조건은 이 셋 중 하나다.

1. positive/negative, counter effect, datum identity를 외부 공급하지 않고 autoregressive string likelihood만으로 동일 relation key를 source/query 양쪽에 생성하는 구성정리,
2. raw GLIM proper-part가 그 식별을 소유한다는 natural `>=5%` mass 및 `>=0.03 BPC` matched-control 증거,
3. 사용자가 generic selector, supplied schema 또는 corpus-growing relation ledger를 최종 core로 명시 허용.
