# GLIM4-P 연속 이론탐색 38차 — 음상징 의미법칙 환원

작성일: 2026-08-29  
상태: `CYCLE_38_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_38
```

## 후보

한국어 의성·의태어의 모음교체, 자음 긴장도, 반복형을 GLIM program rewrite로 표현하고,
같은 변환을 강도·크기·속도 같은 의미축의 재사용 법칙으로 쓴다.

```text
State:       finite phonosemantic rewrite-law state
Write:       observed GLIM alternation instantiates a law
Compose:     reduplication and component rewrite composition
Read:        law-conditioned next legal GLIM branch
Credit:      heldout next-choice loss and MDL
LegalOutput: GLIM-C normal form
```

## 양성과 한계

한국어 음상징은 실재한다. 최근 자료는 한국어 mimetic lexicon 4,999개를 모았고, 기존 연구도
밝은/어두운 모음과 의미 뉘앙스의 체계적 관계를 보고한다. 따라서 `형태 -> 의미`가 완전히
자의적이라는 전면 명제의 반례는 맞다.

그러나 이 자료는 선별된 의성·의태어 사전과 constructed word 평가다. 자연 성인 말뭉치의
전체 적용질량, 다음문자 이득, TRUE/SHUFFLE/TOKEN 증분은 없다. 해당 논문도 자연 단어의
자의적 form-meaning mapping이 음상징 신호를 약화한다고 보고한다. 일반 한국어 full-LM에서
필요한 `>=5%` 적용질량과 `>=0.03 BPC` matched ownership을 뒷받침하지 못한다.

또한 법칙의 실제 언어 단위는 음소·자모 feature다. GLIM stroke program이 jamo보다 더 좋은
원인이라는 근거가 없고 기존 SCRIPT 대조에서는 Jamo가 Stroke/BTS보다 강했다.

## 판정

`VALID_NARROW_LINGUISTIC_LAW__INSUFFICIENT_FOR_GENERAL_GLIM_P`

오타·신조어·아동어 응용으로 목표를 바꾸지 않는다. full-LM 자연질량 없이 별도 데이터셋
실험도 열지 않는다.

## 문헌

- Do Language Models Associate Sound with Meaning?: https://arxiv.org/abs/2511.10045
- The semantic extension of Korean ideophones in newspaper headlines:
  https://doi.org/10.1075/kl.00006.par
- SCRIPT: https://aclanthology.org/2026.findings-acl.104/

