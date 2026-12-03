# GLIM4-P 연속탐색 Cycle 129 — HBR 1M CPU 단발 반증 사전등록

작성일: 2026-08-29  
후보: `GLIM4-P/HBR`  
판정: `READY_FOR_APPROVAL__HBR_ONE_CPU_1M_FALSIFICATION_ONLY`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
GPU = NOT_RUN
USER_APPROVAL_FOR_CODE = REQUIRED
USER_APPROVAL_FOR_RUN = REQUIRED
```

## 고정 주장

```text
H1:
  raw GLIM FORM layer와 prefix-only block relation rail의 결합은
  fixed local base 위 nonlocal next-bit BPC를 줄이며,
  같은 graph·용량의 SHUFFLE/TOKEN form control보다 낫다.

H0:
  semantic block은 context graph가 전부 소유하고 FORM layer는 local spelling만 보므로,
  TRUE의 nonlocal 증분은 controls와 같거나 등록선보다 작다.
```

H1이 맞으면 GLIM bit를 지우지 않는 이산 semantic rail의 첫 자연 양성이다. H0면 hSBM은 generic
topic/class LM으로만 보존하고 GLIM-P 후보에서는 봉인한다.

## 허용 범위

- 기존 frozen cache의 train 앞 `1,000,000` raw character positions.
- train 안에서 앞 `700,000`은 graph/block fit, 뒤 `300,000`은 mixture calibration.
- validation 앞 `200,000`은 오직 최종 평가.
- 공백으로 닫힌 exact raw word span만 사용. BPE, 형태소 분석기, POS, 사전, pretrained model 없음.
- FORM edge는 현대 한글 완성형 음절에만 만든다. 공백·구두점·비한글 문자는 세 arm 모두
  FORM edge 없이 exact raw word node와 공통 local base에서만 처리한다.
- CPU만 사용. hard wall time `7,200s`, peak RSS `16 GiB`에서 강제 중지.
- dependency가 없으면 설치·WSL·대체알고리즘으로 우회하지 않고
  `BLOCKED_DEPENDENCY__NO_INSTALL`로 멈춘다.

## 고정 graph

```text
context segment:
  raw 공백 기준 64개 word span. 마지막 16개 미만 segment는 제외.

WORD node:
  exact GLIM bit sequence of a surface word type.

FORM layer:
  WORD -> 각 constituent character의 58개 signed bit literal multiedges.

CONTEXT layer:
  SEGMENT -> 그 segment에 나온 WORD token multiedges.

forbidden:
  semantic label, document title, future validation word, parser edge, NEXT-token edge,
  exact suffix/follower edge, dense embedding.
```

CONTEXT layer는 순서를 버린다. 이로써 relation rail은 local n-gram을 훔치지 않고 64-word prefix의
topic/context만 제공한다. 순서 예측은 모든 arm에 공통인 frozen local base가 맡는다.

## 세 arm

각 character가 58개 signed literal node에 연결되고 edge 수·bit 길이·graph layer 수는 같다.

```text
TRUE:
  실제 GLIM58 code.

SHUFFLE:
  train 전에 고정 seed로 character와 valid GLIM58 codeword의 대응을 전역 permutation.
  word/context identity와 frequency는 고정하고 part-sharing geometry만 파괴.

TOKEN:
  같은 58자리·signed-literal alphabet에서 각 character에 고정 injective random code를 배정.
  character identity는 보존하지만 C/J/T canonical law는 없음.
```

seed는 `4_129_001` 하나만 사용한다. arm별 block 수·iteration·stopping rule을 따로 튜닝하지 않는다.

모든 arm이 공유하는 local base는 같은 700K에서 다시 세운 canonical TRUE GLIM
order20/order64 count-backoff와 LCC의 exact probability·legal projection 식이다. control code는
HBR FORM graph 안에서만 쓰고 출력과 local base는 항상 실제 GLIM bitstream이다.

## 고정 학습·읽기

1. degree-corrected nested multilayer SBM의 MDL/posterior objective를 사용한다.
2. fit graph에서 group 수와 계층은 비모수 objective가 정한다.
3. evaluation의 새 segment node에는 현재 position보다 앞선 word edge만 순서대로 추가한다.
4. 후보 word `w`는 posterior link likelihood

```text
q(w|prefix) proportional to P(add CONTEXT edge (segment*,w) | observed graph)
```

   로 점수화한다.
5. 현재 word bit-prefix와 일치하는 known word 질량을 GLIM code trie에서 두 legal branch로
   합산한다. 후보가 0이면 frozen local base로 fallback한다.
6. local base와 HBR branch의 convex mixture `lambda`는
   `{0, 1/8, 1/4, 1/2}` 중 calibration 300K raw next-bit NLL 최소값 하나를 선택한다.
   tie는 작은 `lambda`. 같은 규칙을 세 arm에 독립 적용하고 선택값을 모두 보고한다.

## 여섯 메커니즘 계약

| 항목 | 실행계약 |
|---|---|
| State | exact raw FORM graph, CONTEXT graph, nested block IDs/counts, current causal prefix |
| Write | word close 뒤에만 edge 추가; target을 예측 전에 쓰지 않음 |
| Compose | train graph union 뒤 global objective 재계산; block label concat 금지 |
| Read | posterior missing-edge likelihood만 사용; exact follower retrieval 금지 |
| Credit | calibration/validation raw legal next-bit NLL과 graph description bits |
| LegalOutput | candidate trie branch 합 + base fallback으로 매 bit 확률합 1 |

## 성공 관문

아래를 **모두** 만족해야 `PASS_1M`이다.

```text
mechanism:
  every target predicted before Write
  legal mass error <= 1e-12
  no validation edge in fitted partitions
  no dense embedding / pretrained semantic feature

natural mass:
  전체 prefix와 마지막 4 words만 준 HBR branch의 total variation이 1e-6보다 큰
  eval legal-bit decision mass >= 5%

prediction:
  gain_TRUE = BPC_base - BPC_HBR_TRUE >= 0.05 BPC
  margin_SHUFFLE = BPC_HBR_SHUFFLE - BPC_HBR_TRUE >= 0.03 BPC
  margin_TOKEN   = BPC_HBR_TOKEN   - BPC_HBR_TRUE >= 0.03 BPC
  paired document-block bootstrap 95% CI lower bound > 0 for both control margins

compression:
  report |G|, hierarchy, B per layer, model DL, peak RSS, fit/read time
  relation state must be smaller than explicit observed CONTEXT edge list in coded bits
```

topic coherence, clustering 그림, rare-word 사례, overall arm 단독점수는 보조분석일 뿐 성공관문을
대체하지 못한다.

## 즉시 봉인 조건

```text
generic HBR works, TRUE does not beat both controls:
  GENERIC_BLOCK_LM_ONLY__NO_GLIM_OWNERSHIP

eligible nonlocal mass < 5%:
  BLOCK_TOPIC_PRIOR_TOO_NARROW_FOR_GENERAL_GLIM_P

TRUE gain < 0.05 BPC or CI crosses zero:
  FORM_TO_SEMANTIC_BLOCK_BRIDGE_FAIL

state >= explicit edge ledger:
  BLOCK_COMPRESSION_ASSUMPTION_FAIL
```

실패 뒤 segment 32/128, FORM n-gram, block 수, seed, lambda grid, NEXT layer, POS/형태소를 바꿔
재실행하지 않는다. 어느 관문이 실패했는지 그대로 기록하고 HBR 계열을 봉인한다.

## 통과 뒤에도 금지

1M 통과는 Transformer 승리나 일반 의미 완성을 뜻하지 않는다. `10M`, `50M`, GPU, Transformer
대조는 각각 새 승인 전까지 금지한다.

## 승인 뒤에만 만들 파일

```text
GLIM4_P_HBR_1M_LOCAL.py
glim4_p_hbr_1m_results.json
GLIM4_P_HBR_1M_VERDICT_2026-08-29.md
```

현재는 이 사전등록만 완료했다. 코드·학습·GPU는 실행하지 않았다.
