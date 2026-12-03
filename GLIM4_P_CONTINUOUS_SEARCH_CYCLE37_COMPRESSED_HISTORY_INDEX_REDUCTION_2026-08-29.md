# GLIM4-P 연속 이론탐색 37차 — 압축 과거색인 환원

작성일: 2026-08-29  
상태: `CYCLE_37_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_37
```

## 후보

raw GLIM bit history를 그대로 푸는 suffix table 대신 RLBWT, locally-consistent grammar,
string attractor 또는 compressed self-index로 보존하고, 현재 GLIM suffix의 과거 occurrence를
찾아 다음 합법 choice를 예측한다.

```text
State:       compressed index of past GLIM stream + GLIM-C state
Write:       online append and index update
Compose:     compressed block/index merge
Read:        suffix occurrence search and next-branch counts
Credit:      predictive code length
LegalOutput: GLIM-C intersection
```

## 환원

최신 streaming compressed index는 text complexity `delta`에 대해
`O(delta log(n/delta))` 공간을 달성할 수 있다. 그러나 이는 저장한 과거 text의 압축크기이며
최악에는 `delta = Theta(n)`이다. 과거 substring을 보존·검색한다는 의미도 suffix
ledger/CTW/LZ와 같다.

token-level 전단사에서 occurrence 구조는 보존된다. raw GLIM bit에서 더 반복되는 부분은
한 글자 내부 compiler 구조와 형태적 부분공유이며, 이것을 nonlocal semantic state로 셀 수
없다. 정확한 index merge도 저장 자료구조의 Compose이지 재사용 의미법칙의 Compose가 아니다.

## 판정

`BLOCKED_REPEAT__COMPRESSED_LEDGER_IS_STILL_HISTORY_LEDGER`

압축률, BWT run 수, attractor 수를 조정하는 실험은 열지 않는다. 같은 BPC에서 저장량을
줄이는 GLIM-C 공학축에는 쓸 수 있지만 GLIM-P 일반 예측상태는 아니다.

## 문헌

- Compressed Index with Construction in Compressed Space:
  https://doi.org/10.4230/LIPIcs.CPM.2026.25
- Online String Attractors: https://arxiv.org/abs/2407.15599
- Top-k Frequent Patterns in Streams and Parameterized-Space LZ Compression:
  https://doi.org/10.4230/LIPIcs.SEA.2024.9

## 로컬 계보

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE9_PREDICTIVE_MACRO_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE21_CONTEXT_MIXER_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE31_DYNAMIC_MARKOV_CODING_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE33_PARAMETERIZED_STRING_BINDING_REDUCTION_2026-08-29.md`

