# GLIM4-P/RPC 최소 full-loop 계약

날짜: 2026-08-31  
상태: `READY_FOR_APPROVAL__NATURAL_1M_CODE_AND_CPU_ONLY`

## 1. 목적

과거 부품을 따로 시험하는 대신, 이미 양성이 확인된 부품으로 raw character 입력부터 raw character 확률과
생성까지 닫히는 최소 비벡터 예측 루프를 먼저 만든다. 이 기준루프가 생긴 뒤에만 저장기, 관계범위,
형태 backoff, 출력잔차를 한 부품씩 교체한다.

## 2. 고정 입력

- 학습·검증 raw text와 문자 vocabulary는 GLIM4-01 frozen cache를 사용한다.
- 한글 문자는 canonical C/J/T GLIM program으로 가역 변환한다.
- 공백·문장부호·special은 기존 합법 program을 사용한다.
- 단어 경계와 최대 단어 길이는 한 번 고정하고 모든 TRUE/SHUFFLE/TOKEN에서 동일하게 쓴다.
- 외부 tokenizer, embedding, pretrained model, teacher는 사용하지 않는다.
- 규모 `N`의 character fallback과 relation state는 모두 동일한 `train[:N]`만 본다. 기존 40M
  GLIM4-01 checkpoint를 1M/10M에 재사용하지 않는다.

## 3. 논리 상태

```text
S = (
  C_char,       # GLIM4-01 order20/64 next-bit count state
  V_word,       # canonical GLIM word-program prefix trie
  C_relation,   # exact d1·d2 word -> successor sparse count rows
  theta_read,   # sparse log-odds scalar a,b
  P_optional,   # exact joint2, d2 scalar mixture, 104F/I pointer
  B_boundary,   # Compose용 마지막 bit 63개와 마지막 word 2개
  escape_base    # KT 0.5로 고정한 train-only known-word/ESC base mass
)
```

`C_relation`의 d1·d2 log-odds conjunction이 corpus 의미증거를 맡고, `C_char`와 `V_word`가 GLIM 실행·합법 출력과
미등록 단어 fallback을 맡는다. 물리 codec은 논리상태와 분리한다.

## 4. Write와 Compose

### Write

1. 모든 문자를 canonical GLIM bit event로 `C_char`에 기록한다.
2. 완성 단어의 전체 GLIM program을 `V_word` terminal로 기록한다.
3. 직전·두 칸 전 완성 단어에서 후속으로 가는 d1·d2 count를 `C_relation`에 기록한다.
4. exact joint2와 relation pointer는 optional 절제용으로만 기록한다.

relation event는 `RESET`, `OOV`, `KNOWN`을 분리한다. OOV는 거리 slot을 소비하지만 edge endpoint로는
쓰지 않고, RESET만 run을 끊는다. Compose head/tail도 OOV slot을 보존한다.

### Compose

```text
C_relation(A ++ B)
  = count_merge(C_relation(A), C_relation(B))
    + replay(last2_complete_words(A), first2_complete_words(B))

```

terminal trie는 동일 program terminal의 정수 count를 합친다. direct build와 2/3/5 segment Compose의
논리상태가 전수 동일해야 한다. 이 exactness가 깨지면 구현은 중단하지만 관계예측 가설 전체를 죽이지 않는다.

GLIM4-01의 bounded open-address physical hash는 insertion-order 의존 drop이 있으므로 segmented hash merge와
direct hash의 exact equality를 주장하지 않는다. 자연 1M의 Compose gate는 corpus relation ledger에 적용하고,
fallback은 검증된 sequential builder로 만들며 drop rate를 별도 기록한다. DCL V2/HCTW 수리판은 열지 않는다.

## 5. Read

단어 시작 시 unigram과 최근 두 완성 단어의 d1·d2 exact row를 읽는다. unigram 대비 conditional
likelihood ratio를 scalar `a,b`로 곱한다.

```text
p_rel(y) proportional to
  p_unigram(y)
  * [p_d1(y)/p_unigram(y)]^a
  * [p_d2(y)/p_unigram(y)]^b
```

`a,b`는 calibration slice의 log likelihood로만 정하고 validation target을 보지 않는다. history가 짧거나
row가 없으면 해당 expert는 unigram+ESC로 backoff한다. 이렇게 만든 known-word categorical mass를
`pi(w|h)`로 쓰고 미등록 단어에는 ESC mass를 남긴다.

```text
sum_w pi(w | h) + pi(ESC | h) = 1
```

첫 기준루프는 unigram+d1+d2 sparse log-odds를 사용한다. exact joint2, 독립 d2 scalar mixture,
104F/I transfer, 거리 3 이상, 형태 backoff와 document topic은 full loop 뒤 교체할 Read 부품으로 남긴다.

계보 경계: 이 product와 explicit-union exact normalization은 기존 log-linear backoff LM 원리다. 여기서는
새 알고리즘이라고 주장하지 않고, GLIM canonical bit-prefix range와 raw-character legal execution을 검증하기 위한
통제된 relation Read 부품으로만 쓴다.

또한 lexicographic interval 누적합으로 word 확률을 character-prefix 확률로 내리는 것도 기존 방법이다.
GLIM 검증에서는 `TOKEN_LEX`와 맞춘 임의 binary tree를 함께 두어 C/J/T bit 구조의 고유 기여만 분리한다.

### RFL 점수 범위 감사

기존 RFL 결과의 `+0.210332 BPC`는 validation 200,004글자 전체를 직접 예측한 값이 아니다.

```text
한글 word token       48,981
점수화 relation pair  31,810
OOV word              13,497 / 27.56%
OOV word characters   52,090 / raw text의 26.04%
OOV target pair        8,584 / 26.99%
```

OOV target은 철자 GLIM bits가 아니라 ESC bucket 확률 하나로 점수화됐고, 첫 단어와 비단어 문자도
relation loss에 들어가지 않았다. 그러므로 이 수치는 `relation event Read 개선`으로만 보존한다.
full-loop scorer는 모든 raw character와 경계를 한 번씩 점수화하고, 점수 누락 수가 0이어야 한다.

## 6. word mass를 raw character 확률로 정확히 내리는 법

완전한 단어를 먼저 뽑고 뒤 문자를 확률 1로 강제하는 근사 대신, canonical GLIM word-program trie에서
현재 word prefix의 남은 subtree mass를 매 문자마다 조건부 확률로 내린다.

현재 word prefix를 `u`, 다음 합법 문자 program을 `c`라 하자.

```text
K(u)     = sum[ pi(w|h) : word-program(w) has prefix u ]
E(u)     = GLIM4-01 ESC branch가 prefix u를 생성할 누적확률
Z(u)     = K(u) + pi(ESC|h) * E(u)

P(c | u,h) = [K(u+c) + pi(ESC|h)*E(u+c)] / Z(u)
```

단어종결도 terminal mass와 ESC branch의 경계확률을 같은 식으로 계산한다. trie의 모든 child, terminal,
ESC branch를 합하면 정확히 1이어야 한다. 이 방식은 word relation prediction을 raw-character BPC와
합법 GLIM 생성으로 연결하면서 token vector나 deterministic post-hoc decode를 만들지 않는다.

## 7. Credit

- `C_char`, `V_word`, `C_relation`은 관측 정수 count로 갱신한다.
- sparse log-odds `a,b`와 known-word/ESC scalar는 학습 prefix의 마지막 고정 calibration
  slice에서 로그손실로 정한다.
- 검증 target을 본 gate, gradient embedding, hidden teacher는 없다.

## 8. 물리 저장 슬롯

논리상태를 바꾸지 않고 다음을 독립 교체한다.

1. 기준: direct sorted rows.
2. RFL codec: canonical/TOKEN/SHUFFLE/COMMUNITY ordering 비교.
3. exact compiler: LCC dead-state 제거.
4. address/value backend: SDTL + frozen RPPER가 relation-row 형식에도 적용 가능한지 별도 증명.
5. bounded transfer: 104I pointer와 materialized row 비교.

한 codec이 TOKEN보다 크더라도 예측루프는 유지한다. 그 결과는 저장 슬롯의 `LOCAL_FAIL`이다.

## 9. 첫 full-loop에서 반드시 나올 산출물

- validation의 모든 실제 다음 문자에 대한 finite probability
- raw input character 수와 scored character 수의 exact equality
- raw-character BPC
- word-start, word-interior, boundary, known, OOV별 BPC
- exact-row-only 대 exact+transfer의 paired log-loss
- direct 대 segmented Compose 전수 equality
- word categorical mass와 character projection의 정규화 오차
- greedy와 sampled raw-character generation의 legal rate
- 논리 relation graph hash와 각 물리 codec decode hash
- key/index/payload/metadata/checkpoint/peak working-set 분리 회계

## 10. 판정 체계

```text
FATAL_IMPLEMENTATION:
  roundtrip, Compose, decode, probability mass 또는 target likelihood가 깨짐

LOCAL_FAIL:
  한 저장기, Read 부품, 속도, 메모리 또는 한 규모의 대조가 열세

PARTIAL_PASS:
  full loop는 성립하고 일부 품질·구조·공학 축이 양성

SCALE_CANDIDATE:
  full loop 성립 + relation Read 양성 + 측정 가능한 GLIM 구조 이득 하나 이상

FULL_GOAL_PASS:
  1M/10M/50M/100M 다점에서 same-quality total-cost 또는 same-budget quality slope가
  matched controls와 Transformer보다 우수하고 GLIM 고유분이 귀속됨
```

`LOCAL_FAIL` 하나만으로 `SEALED_FAIL`을 쓰지 않는다.

raw-character 모드 전이와 실제 separator 확률의 권위 수식은
`GLIM4_P_RPC_RAW_CHARACTER_SEMANTICS_2026-08-31.md`를 따른다. abstract `BOUNDARY` toy는
그 수식의 집계형 선행검사이며 자연 scorer를 대신하지 않는다.

## 11. 과거 실패와의 비동형 차이

- RFL 1M: word relation oracle와 graph codec 평가였고 raw-character 출력 루프가 없었다.
- RFL 예측부는 저장한 distance-2 lane을 최종 likelihood에 사용하지 않았고 joint two-word context도 없었다.
- 재감사 결과 독립 d2 scalar mixture의 이득은 `+0.000950 BPC`로 작고 104F transfer는 unigram 혼합보다
  `-0.006486 BPC`였다. exact joint2 row도 92.21%가 singleton이라 baseline에서 빼고, d1·d2 sparse
  log-odds conjunction으로 두 관계증거를 Read한다.
- GLIM4-01: character suffix predictor였고 corpus word relation Read가 없었다.
- suffix/cache 계열: observed local successor 보조기였고 word categorical mass를 legal GLIM prefix로
  정확히 투영하는 이중 expert가 없었다.
- DCL/HCTW: 새로운 summary 대수를 만들려 했지만 RPC는 이미 exactness가 검증된 두 count monoid를
  논리상태로 사용하고 물리 compiler를 분리한다.

갱신된 예측은 다음처럼 분리한다.

```text
generic relation 예측:
  relation word mass + ESC fallback의 full raw-character likelihood가 unigram+ESC보다 좋다.

표현 불변식:
  같은 relation word mass를 exact prefix conditionalization하면 TRUE/TOKEN_LEX/임의 binary tree의
  known-word likelihood는 동일하다.

GLIM 고유 미확인:
  C/J/T bit fallback의 OOV 품질 또는 동일 pi 실행의 total-cost slope가 matched controls보다 좋다.
```

따라서 known-word relation 이득을 GLIM code 소유로 쓰지 않는다. 권위 증명은
`GLIM4_P_RPC_REPRESENTATION_INVARIANCE_AND_OWNERSHIP_AUDIT_2026-08-31.md`를 따른다.

## 12. 현재 판정과 다음 관문

```text
판정: NEEDS_EVIDENCE
이유: 수식은 닫혔지만 기존 코드의 실제 trie mass와 GLIM4-01 ESC state를 한 likelihood로 연결하는
      compile/load interface가 아직 검증되지 않았다.
실행하지 않은 것: 코드 작성, CPU 실험, GPU 실험
다음 작업: 기존 함수·artifact를 변경 없이 읽는 interface map과 가장 싼 toy 반례 작성
```

## 13. 기존 코드 interface map

| 필요한 기능 | 기존 권위 함수·artifact | 상태 |
|---|---|---|
| raw corpus·문자표 | `GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz` | 100M train, 2M validation, 1,817 chars 확인 |
| GLIM bit fallback load | `GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_LOCAL.strict_load` | 그대로 재사용 가능 |
| 합법 문자분포 | `legal_log2_distribution` | 그대로 재사용 가능 |
| bit state 전진 | `append_code`, `prompt_state` | 그대로 재사용 가능 |
| 한글 단어 사건 | RFL `token_events` | 경계·최대길이 계약을 별도 고정해야 함 |
| word-program 왕복 | RFL `build_word_programs` | 그대로 재사용 가능 |
| relation Write·Compose | RFL `RelationSummary`, `summarize_events`, `compose` | d1·d2와 boundary2 그대로 재사용 가능 |
| relation Read | RFL count smoothing | d1+unigram 재사용, sparse log-odds normalization 추가, joint2/transfer optional |
| word trie subtree mass | 없음 | 새 interface 필요 |
| known-word/ESC character projection | 없음 | 새 interface 필요 |
| raw-character scorer·generator | 없음 | 새 interface 필요 |

기존 checkpoint의 실제 배열도 확인했다.

```text
cache: train[100,000,000] int32, val[2,000,000] int32, chars[1,817]
GLIM4-01: long keys[45,538,162], short count 2^20,
          vocab code/length[1,817], legal code/length[11,185]
```

따라서 새로 구현해야 할 핵심은 새 관계학습기가 아니라 `word mass -> GLIM character probability` adapter다.

## 14. 종이 위 정규화 반례 검사

known-word trie의 prefix mass가 다음 분할을 만족한다고 하자.

```text
K(u) = K_terminal(u) + sum_c K(u+c)
E(u) = E_boundary(u) + sum_c E(u+c)
```

그러면 RPC의 모든 다음 문자와 단어종결 확률의 분자 합은

```text
K_terminal(u) + sum_c K(u+c)
+ pi(ESC) * [E_boundary(u) + sum_c E(u+c)]
= K(u) + pi(ESC)*E(u)
= Z(u)
```

이므로 정규화 합은 정확히 1이다. 또한 GLIM4-01의 KT smoothing으로 모든 legal branch가 양수이고
`pi(ESC)>0`를 고정하면 `Z(u)>0`라 0으로 나누는 prefix가 없다.

실제 문자열 경로의 조건부 확률을 곱하면 중간 `Z(u)`가 소거되어, 최종 확률은

```text
known word mass + ESC character-model mass
```

와 정확히 같다. 즉 word-level relation likelihood를 raw-character likelihood로 내리는 과정 자체에서
확률을 잃거나 임의 보너스를 만들지 않는다.

반례가 되는 경우는 세 가지다.

1. word terminal과 계속되는 child를 동시에 세지 않아 mass를 버림.
2. ESC branch를 매 문자 새로 섞어 동일 latent branch 계약을 깨뜨림.
3. TOKEN/SHUFFLE arm에서 다른 단어분포나 다른 경계를 써 representation 대조가 아니게 됨.

세 경우를 compile 전 toy에서 직접 막아야 한다.

## 15. 갱신 판정

```text
판정: READY_FOR_APPROVAL__ADAPTER_CODE_AND_TOY_ONLY
채택한 성공 원리:
  RFL d1 relation+unigram Read, sparse d1·d2 log-odds conjunction, GLIM4-01 legal bitflow,
  exact trie mass conservation
과거 실패와의 차이:
  새 의미주소를 만들지 않고 검증된 word distribution을 character joint probability로 정확히 투영
예상 관측:
  toy normalization error <= 1e-12, path-product 대 direct mixture <= 1e-12,
  DIRECT_WORD/TRUE/TOKEN_LEX/ARBITRARY_BINARY/JAMO의 known-word probability 동일,
  toy의 scored-character 누락 0,
  prefix interval range-sum 대 dense enumeration 오차 <= 1e-12
즉시 중단:
  trie mass, ESC latent branch, path telescoping 중 하나라도 불일치
예상 실행:
  CPU toy만, 30초 이내 예상, GPU 0회, 자연 1M 0회
실행할 정확한 명령:
  & 'D:\글림파일들\.python312\python.exe' -X utf8 `
    'D:\글림파일들\GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY.py' `
    --result 'D:\글림파일들\GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY_RESULT_20260831.json'
생성 산출물:
  GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY.py
  GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY_RESULT_20260831.json
  GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY_VERDICT_2026-08-31.md
```

자연 adapter의 최신 고정 정답표는
`GLIM4_P_RPC_RAW_CHARACTER_TOY_LOCKED_VECTORS_2026-08-31.md`이며, 구현은 abstract BOUNDARY뿐 아니라
OUTSIDE/INSIDE와 실제 separator 분해도 함께 통과해야 한다.

canonical GLIM order의 exact prefix-interval range Read는
`GLIM4_P_RPC_PREFIX_INTERVAL_READ_AUDIT_2026-08-31.md`를 따르며, toy에서 dense word enumeration과
동일함을 먼저 확인한다.

## 11. Adapter toy 실행 판정

```text
판정: PASS_ADAPTER_TOY__ADVANCE_TO_NATURAL_1M_PREVIEW
실행: 합성 CPU toy 1회, 20/20 gate PASS
자연 corpus·checkpoint 읽기: 0회
GPU 호출: 0회
증명 범위: adapter 확률보존, representation invariance, RESET/OOV 및 Compose 의미론
미확인: 자연 BPC, GLIM 고유 이득, scale, Transformer 비교
```

상세 증거는 `GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY_VERDICT_2026-08-31.md`에 고정한다.

## 16. 자연 1M 사전등록 판정

```text
판정: READY_FOR_APPROVAL__NATURAL_1M_CODE_AND_CPU_ONLY
범위: 코드 1개 + CPU 1M full-loop 1회
validation: cache ID last-200K, 정확히 200,000 symbol
GPU: 0회
```

정확한 입력 hash·명령·성공/중단 gate는
`GLIM4_P_RPC_NATURAL_1M_PREFLIGHT_AND_PREREG_2026-08-31.md`를 따른다.
