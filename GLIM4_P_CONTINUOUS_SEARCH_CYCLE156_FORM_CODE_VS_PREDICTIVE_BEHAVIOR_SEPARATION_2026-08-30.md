# GLIM4-P 연속 이론탐색 156차 — form code와 predictive behavior의 분리

작성일: 2026-08-30  
상태: `CYCLE_156_FORM_COMPRESSION_SEPARATION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_156
```

## 이번 감사 질문

자모·부분문자 구조가 어휘 form을 크게 압축하거나 OOV 표본효율을 높인다는 양성 결과가
GLIM-P의 장거리 다음기호 예측법칙까지 지지하는가를 분리한다.

## 직접 문헌

- Stratos(2017)는 한글을 결정적으로 자모 분해해 입력공간을 크게 줄이고, supervised dependency parser의
  lexical BiLSTM에서 OOV와 LAS를 개선했다. 양성 원인은 canonical form sharing이지만 장거리 관계를
  읽는 기관은 자모 자체가 아니라 supervised BiLSTM이다.
  <https://aclanthology.org/D17-1075/>
- Pimentel et al.(2021)은 morphology와 graphotactics가 여러 언어의 자연 lexicon code length 대부분을
  설명할 수 있음을 보였다. 그러나 대상은 meaning-to-wordform lexicon code이며, 구현도 character LSTM,
  lookup embedding, adaptor를 사용한다. context-conditioned next-symbol predictive behavior의 압축 증거는 아니다.
  <https://aclanthology.org/2021.naacl-main.350/>

둘은 GLIM-C의 form 표현·조립에는 양성이다. GLIM-P의 nonlocal predictive law에는 아직 양성이 아니다.

## 분리 정리

lexicon의 form 집합 `F={f_i}`와 각 form이 문맥에서 보이는 predictive behavior `b_i`를 구분한다.

```text
L_joint
  = L(form_law)
  + L(behavior_map | form_law)
  + L(data | form_law, behavior_map)
```

같은 `F`와 같은 GLIM form law를 고정한 채 `b_i`를 form 사이에서 임의 전단사 치환할 수 있다.
이때 `L(form_law)`는 한 bit도 변하지 않지만, form law로부터 behavior를 복원할 수 없다면
`L(behavior_map | form_law)`는 최대 `N log2(R)` 독립 예외 하한으로 돌아간다.

따라서 다음 명제는 일반적으로 거짓이다.

```text
canonical form compression  =>  nonlocal predictive-law compression
```

Cycle28의 TRUE-control 차분 credit를 학습목표로 다시 쓰는 것도 해결이 아니다. 그것은 제한학습기의
surface/sample-efficiency를 고를 수 있지만 arbitrary binding이나 장거리 의미 state를 새로 만들지 않는다.

## 권위 관문 교정

GLIM proper-part의 값은 정보량 증가가 아니라 고정 학습예산 `B`, 표본수 `N`에서 predictive behavior를
더 짧게 배우는 귀납편향으로만 주장한다. full identity `X`가 주어지면 `Z_GLIM(X)`은 결정적 함수라
추가 mutual information이 생겼다고 말하지 않는다.

```text
Regret_TRUE(B,N) <= Regret_best_control(B,N) - 0.03 BPC
covered nonlocal prediction mass >= 5%

MDL_TRUE
  = L(form_law)
  + L(behavior exceptions | form_law)
  + L(data residual)
  + L(model/search)
```

다음 후보는 raw 자연어에서 canonical partial-code law가 `behavior exceptions` 또는 nonlocal residual을
matched SHUFFLE/TOKEN보다 실제로 줄인다는 증거를 먼저 내야 한다. form vocabulary, OOV, 입력 parameter,
phonotactics 개선만으로는 이 관문을 통과하지 않는다.

## 판정

`NO_READY__FORM_CODE_COMPRESSION_DOES_NOT_IMPLY_PREDICTIVE_BEHAVIOR_COMPRESSION`

새 알고리즘은 아직 없다. 다만 양성 문헌을 GLIM-C 증거로 잘못 승격시키는 경로를 닫았고,
Cycle155의 lexical override 하한을 form/behavior 분리 MDL로 강화했다. 다음 탐색 입력은 새 state 이름이
아니라 raw 자연어의 비국소 form-future coupling 또는 그와 동등한 natural behavior-law 양성이다.

