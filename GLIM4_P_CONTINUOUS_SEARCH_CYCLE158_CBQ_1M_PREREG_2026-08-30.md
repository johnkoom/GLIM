# GLIM4-P 연속탐색 Cycle 158 — CBQ 1M CPU 자연증거 사전등록

후보명: `GLIM4-P/CBQ` — Canonical Behavior Quotient  
작성일: 2026-08-30  
상태: `READY_FOR_AUTHORIZED_1M_CPU_EVIDENCE_GATE`

```text
CODE = TO_BE_IMPLEMENTED_ONCE
TRAINING = AUTHORIZED_1M_CPU_EVIDENCE_GATE_ONLY
GPU = NOT_ALLOWED
10M_50M = NOT_ALLOWED
```

## 재개 근거

Jee, Tamariz, Shillcock(2022)은 실제 한국어 인터넷 말뭉치의 712개 일음절 어절에서
phonological distance와 LSA context-semantic distance가 `r=-0.13`이며, onset·vowel보다
coda와 rhyme의 systematicity가 강하다고 보고했다. 선별된 의태어 의미표가 아니라 자연
surrounding context에서 나온 양성이므로 Cycle125가 요구한 새 증거원에 해당한다.

<https://doi.org/10.1007/s10831-022-09234-6>

단, 이 연구는 type-level 거리상관이고 matched GLIM control·next-choice BPC·token mass가 없다.
따라서 성공으로 승격하지 않고 아래 한 번의 반증 gate만 연다.

## 가설

raw GLIM58 종성 literal이 단일음절 어절들의 비국소 predictive behavior를 공유한다면,
완전히 다른 source type에서 배운 종성별 분포가 4어절 뒤 첫 한글의 heldout log-loss를
즉시 앞 어절과 source 빈도만 쓰는 TOKEN backoff 및 matched SHUFFLE보다 낮춘다.

```text
source = 한글 1음절 어절 w_t
local condition = w_(t+3)의 마지막 한글 identity
target = w_(t+4)의 첫 한글 identity
canonical key = GLIM58의 raw coda-length+coda-literal 23 bits
```

같은 target site는 한 번만 센다. 문장종료 문자를 건너지 않는다.

## 고정 자료·split

```text
cache: glim_61_corpus_cache_50m.npz
train: train[0:1,000,000]
eval:  val[0:200,000]
word:  non-Hangul로 분리된 maximal Hangul run
sentence reset: CR/LF, . ! ? 。 ！ ？
horizon: exactly 4 Hangul runs
type CV: sha256(UTF-8 source)[0] mod 5, five folds
frequency bin: floor(log2(train source-event count)), cap 15
```

각 fold는 그 fold의 source type이 만든 train event를 전부 제외하고 같은 fold type의 eval event만
채점한다. 따라서 full source identity lookup은 eval behavior를 저장할 수 없다.

## matched arms

```text
TOKEN:
  KT(1/2) posterior keyed by (local identity, source frequency bin)

TRUE:
  fixed 1/2 mixture of TOKEN posterior and
  KT(1/2) posterior keyed by (local identity, frequency bin, GLIM coda literal)

SHUFFLE x16:
  source types의 coda literal을 exact frequency bin 안에서 train 전 고정 permutation;
  TRUE와 동일 key 수, smoothing, mixture, split, targets
```

source coda는 Unicode category label로 직접 읽지 않고 GLIM58 frame을 구성한 뒤 마지막
`5+18` literal bits에서 읽는다. learned embedding, vector semantic state, parser, 형태소분석기,
외부 모델, 의미 label은 0이다.

## 여섯 메커니즘

- State: fold별 `(local, frequency, coda-literal) -> target counts`와 TOKEN backoff counts.
- Write: source GLIM coda literal과 4어절 뒤 target을 train-only integer count에 누적.
- Compose: 분리 구간의 sufficient count를 정수 덧셈으로 exact 합성.
- Read: 현재 source coda literal과 local condition으로 fixed mixture posterior를 선택.
- Credit: untouched eval target의 log2-loss와 table bytes.
- LegalOutput: character posterior는 각 문자의 GLIM58 legal leaf mass로 놓고 prefix 합으로
  0/1 branch를 exact 정규화할 수 있다.

CBQ는 arbitrary binding 기관이 아니라 Cycle90의 quotient backend에 natural nonlocal class가
실재하는지 확인하는 선행 gate다. 통과해야만 dynamic Write/Read 확장을 새로 설계한다.

## 성공 문턱

다음을 전부 통과할 때만 `NATURAL_BEHAVIOR_LAW_POSITIVE`로 승격한다.

```text
integrity:
  train/eval overlap = 0
  eval target-site duplicate = 0
  source-type holdout violations = 0
  external model/label = 0

reach:
  eval event mass = scored unique target sites / 200,000 >= 5%

quality, eval-char normalized:
  TRUE - TOKEN >= +0.03 BPC
  TRUE - best of 16 SHUFFLE >= +0.03 BPC
  each of 5 fold TRUE-TOKEN margin > 0

mechanism:
  coda-specific row count > 0
  deleting coda rail returns bit-identical TOKEN loss
```

## 즉시 중단·봉인

문턱 하나라도 실패하면 `CBQ_CODA_FAR_BEHAVIOR_SEALED_FAIL_1M`이다. horizon, source 길이,
onset/vowel/rhyme 조합, local condition, smoothing, mixture, frequency bin, fold, SHUFFLE seed를
바꿔 재시험하지 않는다. descriptive 하위집단을 성공으로 세지 않는다.

## 허용 산출물

```text
GLIM4_P_CBQ_1M_LOCAL.py
glim4_p_cbq_1m_results.json
GLIM4_P_CBQ_1M_VERDICT_2026-08-30.md
```

