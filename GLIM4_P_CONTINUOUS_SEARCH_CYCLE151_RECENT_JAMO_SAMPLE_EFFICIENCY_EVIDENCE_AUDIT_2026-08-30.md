# GLIM4-P 연속탐색 Cycle 151 — 최근 자모 표본효율·의미증거 감사

작성일: 2026-08-30  
판정: `JAMO_LOW_RESOURCE_BIAS_CONFIRMED__NONLOCAL_GLIM_P_LAW_NOT_CONFIRMED`

## 활성 GOAL 카드

```text
미해결 병목:
  canonical GLIM proper-part가 자연 비국소 관계의 제한학습 MDL·표본복잡도를 controls보다 줄이는가.

이번 감사:
  최근 자모 분해 양성을 Cycle150의 교정된 관문에만 대입한다.

우회 방지:
  번역·파싱을 새 목표로 삼지 않고 general next-loss relation state 증거만 본다.
```

## 양성

2025 저자원 한국어 번역 연구는 자모 기반 subword가 restricted-vocabulary·low-resource 조건에서 음절·byte
기반 모델보다 일관되게 좋았다고 보고했다. 자모 분해의 유한표본·어휘 parameter bias가 실재한다는 증거다.

근거: https://aclanthology.org/2025.loresmt-1.8/

EACL 2023은 three-hot 자모 입력·출력으로 embedding parameter를 `11.4M -> 36K`, 즉 `99.6%` 줄이고
보고된 번역 품질 손실이 없었다. 2017 자모 architecture도 관측공간을 원래의 `1.6%`로 줄이며 dependency
parsing lexical baseline을 개선했다고 보고했다.

근거:
- https://aclanthology.org/2023.eacl-main.172/
- https://arxiv.org/abs/1707.06341

## 음성 경계

2025 Sino-Korean morpheme 연구는 같은 한글 음절을 공유하는 real/fake semantic neighbor를 비교했으나,
BERT와 fastText의 차이가 주로 실험 단어 빈도에 의해 설명됐다고 보고했다. 표면 Hangul 공유가 자동으로
형태소 의미 이해를 만들지는 않는다는 직접 경고다.

근거: https://aclanthology.org/2025.findings-emnlp.569/

## Cycle150 관문 대입

```text
확인됨:
  canonical jamo decomposition -> 더 작은 input/output vocabulary와 저자원 bias.

확인 안 됨:
  matched random decomposition 대비 nonlocal residual BPC >= 0.03.
  raw literal이 runtime relation Write/Read를 만든다.
  natural nonlocal 적용질량 >= 5%.
  GLIM stroke program이 plain jamo보다 더 짧은 predictive law다.
```

세 양성 연구의 predictor는 neural embedding/Transformer 계열이고, 비교도 canonical 대 capacity-matched
SHUFFLE/TOKEN이 아니다. 따라서 GLIM-C/parameter sharing을 강화하지만 GLIM-P State 후보는 제공하지 않는다.

## 실행 판정

```text
STATE_HYPOTHESIS = NONE
CODE = NOT_WRITTEN
CPU_RUN = NOT_RUN
GPU_RUN = NOT_RUN
NEXT = THREE_PAPER_STATE_CANDIDATE_REDUCTION
```
