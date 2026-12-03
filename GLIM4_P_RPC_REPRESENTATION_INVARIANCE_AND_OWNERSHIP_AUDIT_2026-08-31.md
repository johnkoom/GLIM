# GLIM4-P/RPC 표현 불변성과 GLIM 소유권 감사

날짜: 2026-08-31  
판정: `KNOWN_WORD_QUALITY_CODE_INVARIANT__GLIM_OWNERSHIP_NARROWED`

## 1. 정확한 정리

관계 Read가 만든 정규화 word 분포를 `pi(w|h)`라 하고, word를 어떤 가역 prefix tree 경로 `phi(w)`에
배치한다. 경로 prefix `u`의 질량을 다음처럼 둔다.

```text
M_phi(u|h) = sum[pi(w|h) : u is a prefix of phi(w)]
T_phi(u|h) = sum[pi(w|h) : phi(w) = u]
```

다음 branch와 terminal 확률을

```text
P(b|u,h)        = M_phi(ub|h) / M_phi(u|h)
P(terminal|u,h) = T_phi(u|h) / M_phi(u|h)
```

로 읽으면, 한 word 경로의 곱은 중간 질량이 전부 소거되어 정확히 `pi(w|h)`가 된다.

```text
product(path branch probabilities) * terminal probability = pi(w|h)
```

따라서 같은 `pi`, 같은 vocabulary, exact arithmetic을 쓰는 한 canonical GLIM, Unicode 문자 trie,
임의 binary tree는 **known-word likelihood가 수학적으로 같다**. code order는 품질을 만들지 않는다.

이 결과는 Roark & Gutkin(2022)이 word LM 확률을 lexicographic prefix interval의 누적합 차이로 문자확률에
내리는 기존 방법과도 일치한다: https://aclanthology.org/2022.slpat-1.1/

## 2. 현재 full loop에서 품질을 실제로 만드는 곳

```text
corpus word/context/successor counts
  -> unigram+d1+d2 relation distribution pi
  -> known-word likelihood
```

여기까지 품질의 원인은 corpus relation count와 smoothing/Read이며 generic이다. GLIM code는 `pi`를 정확히
실행하는 경로다.

GLIM code가 raw-character BPC를 바꿀 수 있는 곳은 다음뿐이다.

1. GLIM4-01 bitflow가 맡는 ESC/OOV 철자 분포 `q`.
2. 제한 저장·근사·pruning에서 code 구조가 만드는 서로 다른 오차.
3. 같은 확률을 실행할 때의 lexicon/index bytes, lookup latency, working set, legal decoder 비용.

1번은 GLIM-C/character fallback의 품질이며 relation GLIM-P 품질이 아니다. 2번은 exact baseline 통과 뒤
별도 budget 실험이어야 한다. 3번은 품질이 아니라 공학 축이다.

## 3. raw-character mixture의 불변성

known branch와 ESC character branch가 같은 표면 word를 만들 수 있을 때 직접 표면확률은

```text
P(surface word x | h)
  = pi_known(x|h) + pi(ESC|h) * q_chars(x|char_history)
```

이다. adapter의 character/bit 조건부 곱은 이 합으로 정확히 telescope해야 한다. 같은 `pi`와 같은 `q`를
다른 code path로 표현하면 표면확률도 같다. 따라서 adapter toy의 목적은 GLIM 품질증명이 아니라
정규화·누락·이중계산 오류 제거다.

whole-word/character/OOV mixture 자체도 기존 open-vocabulary LM 계열이다:

- Cotterell et al. 2018: https://aclanthology.org/N18-2085/
- Matthews et al. 2018: https://aclanthology.org/N18-1130/

## 4. 대조군 계약

| arm | 실행 표현 | 검증 역할 |
|---|---|---|
| `DIRECT_WORD` | word ID의 `pi` 직접 조회 | 정확 likelihood 기준 |
| `TOKEN_LEX_CHAR` | Unicode lexical word trie | generic 문자-prefix interval |
| `ARBITRARY_BINARY` | 길이·leaf 수를 맞춘 임의 binary tree | binary tree 일반효과 |
| `JAMO_CJT` | 표준 한글 C/J/T 분해 경로 | 한글 성분분해 일반효과 |
| `TRUE_GLIM` | canonical GLIM C/J/T bit program | GLIM 실행효과 |

모든 arm은 같은 raw corpus, word boundary, vocabulary, relation row, `pi`, ESC prior를 쓴다.

필수 불변식:

```text
max_abs(word_probability_arm - DIRECT_WORD) <= 1e-12
known_word_NLL_arm == DIRECT_WORD_NLL within 1e-12
scored_raw_characters == raw_validation_characters
probability_mass_error <= 1e-12
```

fallback 품질을 비교할 때는 `q`를 고정한 실행 대조와, 각 표현의 native fallback을 쓰는 귀납편향 대조를
분리한다. 둘을 한 표의 `TRUE 우위`로 합치지 않는다.

## 5. 판정식

```text
relation quality:
  DIRECT_WORD의 unigram 대비 d1/d2 raw-character delta

GLIM-C fallback quality:
  OOV/rare subset에서 TRUE_GLIM_q - matched JAMO/TOKEN_q

GLIM execution engineering:
  동일 pi에서 total bytes, build time, p50/p95 read, generation latency, peak memory, power

GLIM-P proper-part quality:
  현재 exact RFL 구조에서는 0으로 예측됨
  pi 자체가 GLIM proper-part에 의존하는 새 Write/Read가 생기기 전에는 주장 금지
```

## 6. 즉시 반례

- 같은 `pi`인데 known-word NLL이 arm마다 다르면 구현 오류다.
- known-word 구간에서 TRUE BPC 우위를 주장하면 code 경로와 relation 분포가 섞인 confound다.
- TRUE 이득이 OOV에만 있으면 GLIM-C fallback의 국소 양성이지 GLIM-P 관계기관 성공이 아니다.
- 품질이 같아도 TRUE의 total bytes/latency slope가 좋으면 공학 축 `PASS`다.
- TOKEN/임의 tree보다 공학 이득도 없으면 GLIM은 legal representation으로만 남고 우위는 `미확인/음성`이다.

## 7. 현재 결론

```text
맞음:
  current RPC는 canonical GLIM bits를 Write key, prefix Read, LegalOutput까지 보존한다.
  corpus relation body의 full raw-character 품질을 측정하는 통합 기준선으로 필요하다.

틀림:
  exact word distribution을 GLIM bit path로 내리는 것만으로 BPC가 좋아진다.
  prefix interval 또는 word/character adapter가 새 GLIM 예측수학이다.

미확인:
  GLIM4-01 fallback의 OOV 이득과 GLIM 실행기의 total-cost slope가 matched controls보다 좋은가.
```

다음 adapter toy는 이 정리의 전수 exactness 검사로 유지한다. 통과 뒤 1M은 relation 품질과 GLIM 실행비용을
서로 다른 축으로 보고한다.
