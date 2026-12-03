# GLIM4-P 연속 이론탐색 44차 — GLIM Adaptor Grammar 환원

작성일: 2026-08-29  
상태: `CYCLE_44_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_44
```

## 새 양성 근거

2026 한국어 아동·성인 발화 분절 연구에서 Adaptor Grammar는 비교한 통계적 분절기들보다
일관되게 강했고, 저자들은 한국어의 음절경계·교착형태와 Pitman-Yor식 빈번 구조 재사용의
정렬을 원인으로 해석했다. raw sequence에서 계층 단위를 발견하는 실제 성공원리다.

## GLIM 후보식

```text
State:       GLIM-C terminal을 가진 adaptor grammar와 현재 parse forest
Write:       새 choice path를 shift하고 반복 subtree를 adaptor에 cache
Compose:     grammar derivation 및 span semiring 합성
Read:        prefix forest가 주는 다음 legal branch posterior
Credit:      Bayesian grammar likelihood / prequential code length
LegalOutput: GLIM-C intersection
```

## 목표 대조

그러나 외부 양성은 word-segmentation F1이며 full-LM BPC, 장거리 binding, query read가 아니다.
Adaptor cache는 관측된 subtree/wordform을 저장하는 corpus-growing grammar ledger다. cache를
유한 rule로만 줄이면 PCFG/parse-forest이고 code permutation에 불변이다.

canonical GLIM terminal이 줄 수 있는 추가분은 자모·형태 partial sharing이다. 로컬 직접
증거에서는 word-program 적용질량 `0.347%`, GAST `0.027%`, morphology connection은 local보다
악화, suffix induction은 TOKEN ownership 문을 실패했다. 50M Transformer와의 기존 격차를
메울 보수 하한이 없다.

## 판정

`VALID_KOREAN_SEGMENTER__BLOCKED_AS_GENERAL_GLIM_P_AND_LEDGER`

cache discount, grammar depth, nonterminal 수, terminal bit order를 튜닝하는 실험은 열지 않는다.

## 문헌

- The Alignment between Language Properties and Computational Algorithms Enhances Statistical
  Word Segmentation: https://doi.org/10.1017/S0305000926100646

## 로컬 계보

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE21_CONTEXT_MIXER_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE25_MORPHOPHONOLOGICAL_REWRITE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE32_PROBABILISTIC_PARSE_FOREST_REDUCTION_2026-08-29.md`
- `GLIM4_02_GAST_NATURAL_SCOPE_POST_AUDIT_2026-08-27.md`

