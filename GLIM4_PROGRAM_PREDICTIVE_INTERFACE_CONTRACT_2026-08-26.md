# GLIM4 program / predictive-state 경계 계약

작성일: 2026-08-26  
상태: `SEALED_BEFORE_NEXT_EXPERIMENT`

## 기본가설

GLIM은 의미정보를 새로 만드는 부호가 아니라 **실행 가능한 한글 조립언어**다. 장거리
의미예측은 별도 predictive-state가 맡는다. GLIM 소유권은 두 층을 섞어 주장하지 않고,
다음 셋 중 하나가 실제로 측정될 때만 인정한다.

1. 같은 BPC에서 저장량·지연·에너지 감소
2. 같은 비용에서 절약분 재투자 후 BPC 또는 장문맥 우위
3. 학습에 없던 글자의 조립 품질 우위

## 층별 계약

### GLIM program layer

- 전체 합법어 11,185개를 prefix-free grammar로 파싱·생성한다.
- 최소 right-language DAG의 240 states, 59 choice states를 사용한다.
- forced transition은 확률 1로 실행하고 predictive-state 연산을 하지 않는다.
- choice transition만 확률을 받아 글자확률을 branch product로 만든다.
- 합법언어 전체 확률합은 항상 1이어야 한다.
- canonical GLIM, 같은 codeword multiset의 TOKEN, 빈도대 SHUFFLE를 같은 실행기로 돌린다.

### predictive-state layer

- 입력은 `(현재 choice-state, 관측 branch bit, boundary)` 사건뿐이다.
- 출력은 다음 choice-state에서의 Bernoulli logit 하나다.
- 상태는 고정 크기이며 corpus row·suffix·문장별 주소를 저장하지 않는다.
- 이 층의 장거리 성능은 범용 sequence 능력으로 기록하고 GLIM 소유라고 선포하지 않는다.
- TRUE 대 TOKEN/SHUFFLE 차이만 program assignment의 소유분으로 기록한다.

### 금지할 섞기

- predictive-state가 문자 ID를 직접 입력받거나 문자별 output row를 가지면 계약 실패다.
- program layer가 suffix table·exact context row를 들고 있으면 GLIM4-01 장부의 재표기다.
- GLIM grammar의 합법성 이득과 predictive-state의 문맥 이득을 합쳐 GLIM 고유분이라 부르지 않는다.
- 기존 order64, CTW/PPM, KPS/TAPES, field-conv, recurrent bit lattice의 폭·깊이 조정은 하지 않는다.

## 첫 단일 후보

`CEPS = Choice-Event Predictive State`

```text
GLIM codeword
  -> 최소 grammar 실행
  -> forced bit 건너뜀
  -> choice event만 고정크기 recurrent state에 순차 입력
  -> 다음 choice의 0/1 확률
  -> exact-normalized legal character probability
```

이 후보가 기존 계보와 다른 지점은 64-bit frame을 한 번에 벡터화하거나 bit-position별
상태를 두지 않고, **합법 프로그램에서 실제 선택이 일어나는 사건만 시간축으로 실행**한다는
점이다. 장거리 상태 자체는 새 원리라고 주장하지 않는다. 새 주장은 `program 실행층과
범용 상태층의 정확 분리` 및 `forced-bit 제거가 가능한 exact output interface`다.

## 반증 조건

자연 실험은 정확히 한 번만 한다. 다음 중 하나면 CEPS를 종료한다.

1. 합법언어 확률합 오차가 `1e-10`을 넘는다.
2. TRUE/TOKEN/SHUFFLE의 parameter·초기확률·codeword multiset 계약이 다르다.
3. 동일 split token bigram보다 절대 BPC가 나쁘고, 그 차이를 상쇄할 실측 비용이득도 없다.
4. 빈도대 SHUFFLE 대비 TRUE 우위가 재현되지 않는다.
5. 문자당 choice 수와 실제 처리량을 포함한 비용에서 flat 문자 predictor보다 이점이 없다.

실패하면 hidden 폭·층·학습률을 바꿔 재시험하지 않는다. 결과 뒤에 기본가설 방향,
GLIM 공학구조, 600번대 이후 전체 실패사를 다시 감사한 뒤 다음 가설 하나만 연다.

## 중복 감사 근거

- `GLIM3_700_KPS_FUSED_CUDA_판정.md`: 문자별 프로그램 작용자 recurrence
- `GLIM3_701_TAPES_판정.md`: 초·중·종 tensor-mode 작용자
- `GLIM3_712_GFBM_판정.md`: fixed 64-bit frame order model
- `GLIM3_713_GVES_판정.md`: raw variable executable bit count model
- `GLIM3_714_EGGP_판정.md`: 사후 exact grammar projection
- `GLIM_GACTM_CTW_판정.md`: grammar-state별 CTW
- `GLIM4_01_TO_02_RECURRENT_BIT_LATTICE_사전설계.md`: 64 bit-position 병렬 recurrent state

CEPS는 위 모델의 노브 변경이 아니라 `choice event stream + 별도 generic state + exact
online grammar`의 경계 실험이다. 성능이 나와도 recurrent state 자체를 GLIM 발명이라고
주장하지 않는다.
