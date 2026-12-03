# GLIM4-P/RPC 코드 전 증거 감사

날짜: 2026-08-31  
판정: `ADAPTER_TOY_READY__FULL_1M_NOT_YET_READY`

## 확인한 현재 산출물

- 고정 cache: train `100,000,000` int32, validation `2,000,000` int32, 문자표 `1,817`.
- GLIM4-01 40M checkpoint: long row `45,538,162`, order20 table `2^20`, legal code `11,185`.
- RFL 1M: Compose·네 codec decode·legal word mass exact, relation expert 국소 이득 `+0.2103319883`.
- SDTL/RPPER 100M: GLIM4-01 frozen address+posterior `78,156,364 B`, end-to-end p95 `6.533us`.

## RFL 점수의 실제 범위

RFL이 사용한 validation last-200K를 같은 함수로 다시 읽었다.

| 항목 | 값 |
|---|---:|
| raw characters | 200,004 |
| 한글 word token | 48,981 |
| known word token | 35,484 |
| OOV word token | 13,497 (`27.56%`) |
| OOV word characters | 52,090 (`26.04%`) |
| score된 relation pair | 31,810 |
| OOV target pair | 8,584 (`26.99%`) |
| relation exact-row 환산 | 2.489027 BPC |
| relation Bayes-read 환산 | 2.278695 BPC |

이 BPC는 relation event bits를 raw character 수로 나눈 값이다. OOV 철자, 문장 첫 단어,
공백·구두점·기타 문자의 실제 next-character likelihood가 없다. 따라서 절대 BPC는 GLIM4-01이나
Transformer와 비교 불가다. 두 relation expert 사이의 `+0.210332` 차이만 국소 양성으로 보존한다.

## 문자 coverage 계약

같은 validation에서 RFL regex가 관계사건으로 소비하지 않는 non-space non-Hangul 문자는 `2,973`,
전체의 `1.486%`였다. 주로 쉼표 `1,236`, 큰따옴표 `857`, 작은따옴표 `746`이다.

- 관계장부는 이 문자를 `transparent`, `boundary`, `special event` 중 하나로 명시해야 한다.
- 첫 full-loop 기준은 기존 RFL 논리그래프를 바꾸지 않기 위해 `transparent`로 동결한다.
- 다만 raw-character scorer에서는 GLIM4-01 branch로 전부 한 번씩 점수화한다.
- punctuation 정책 변경은 나중의 독립 Read/segmentation 부품 실험으로만 허용한다.

## validation split 불일치

- RFL 1M은 cache validation의 마지막 200K를 사용했다.
- 기존 GLIM4-01 1M scale 결과는 validation의 첫 200K에서 1,024 위치 표본만 평가했다.

따라서 기존 두 BPC를 합쳐 full-loop 성능이라고 쓰면 틀리다. RPC 1M은 split과 전체 위치를 하나로
고정해 character-only, relation+ESC, TRUE/SHUFFLE/TOKEN을 모두 다시 점수화해야 한다.

## 기존 interface 재사용 가능성

### 변경 없이 읽을 수 있음

- RFL `token_events`, `build_word_programs`, `RelationSummary`, `compose`.
- RFL `expert_probabilities`, `calibrated_mixture_weight`.
- GLIM4-01 `strict_load`, `sparse_probability_one`, `legal_log2_distribution`, `append_code`.

### 아직 없음

- word-program prefix trie의 subtree probability mass.
- known-word latent branch와 ESC character branch의 exact prefix posterior.
- 모든 raw character와 boundary를 한 번씩 세는 scorer.
- relation row와 character fallback을 함께 쓰는 generator.

## 코드 전 수학 판정

word trie mass `K(u)`와 ESC character prefix mass `E(u)`를 한 latent mixture로 유지하면

```text
Z(u) = K(u) + pi(ESC)E(u)
P(c|u,h) = [K(u+c) + pi(ESC)E(u+c)] / Z(u)
```

이고 child+terminal 분할로 다음 사건 확률의 합은 정확히 1이다. 경로곱에서는 중간 `Z(u)`가 소거되므로
direct known-word/ESC mixture와 동일하다. 수학적 blocker는 발견되지 않았다.

## 현재 필요한 최소 증거

자연 1M 전에 synthetic trie와 positive fallback을 사용해 다음만 검사한다.

1. 모든 prefix의 child+terminal+ESC 합 `1 ± 1e-12`.
2. sequential path product와 direct mixture 오차 `<=1e-12`.
3. 알려진 단어, 다른 단어의 prefix인 단어, OOV, boundary 네 경우 통과.
4. 매 문자 ESC를 새로 섞는 잘못된 구현이 반례에서 반드시 실패.
5. scored event 수가 synthetic raw event 수와 정확히 같음.

이 toy가 통과해도 자연 품질, RFL full BPC, GLIM 소유권, Transformer 우위는 전부 미확인이다.

## 판정

```text
맞음:
  RFL relation Read에는 국소 양성 신호가 있다.
  prefix latent-mixture로 word 확률을 legal raw-character 확률에 정확히 연결할 수 있다.

틀림:
  RFL 2.278695를 완전 LM BPC라고 부르는 것.
  기존 GLIM4-01 1M과 RFL 1M을 그대로 합치면 같은 split의 full-loop가 된다는 것.

미확인:
  ESC 철자비용을 포함해도 relation 이득이 유지되는가.
  full-loop가 character-only GLIM4-01보다 좋은가.

다음 gate:
  READY_FOR_APPROVAL__ADAPTER_CODE_AND_TOY_ONLY
```

고정 toy 정답표: `GLIM4_P_RPC_ADAPTER_TOY_LOCKED_VECTORS_2026-08-31.md`  
SHA-256: `89224CED21B1BDA41386BD8D01688ADECD1AE144F5975B257CD4D5204B517A19`

자연 raw-character mode·separator 최신 정답표:
`GLIM4_P_RPC_RAW_CHARACTER_TOY_LOCKED_VECTORS_2026-08-31.md`  
SHA-256: `0CEB8A7BA424E978D5C84C097998A3D1BAD740D48B71D0EA29F4FC528F9A8D7B`
