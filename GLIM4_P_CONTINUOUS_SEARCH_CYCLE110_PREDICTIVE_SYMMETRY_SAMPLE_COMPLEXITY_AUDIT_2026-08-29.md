# GLIM4-P 연속탐색 Cycle 110 — predictive symmetry와 표본복잡도 감사

작성일: 2026-08-29  
판정: `NO_NEW_HYPOTHESIS__NO_NATURAL_GLIM_PREDICTIVE_SYMMETRY`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

canonical GLIM이 TOKEN/SHUFFLE보다 작은 predictive circuit 또는 적은 표본으로 같은 자연법칙을 학습하게 만드는 직접 원리가 있는가?

구조표현의 표본효율 이득은 알려진 task symmetry를 architecture가 공유할 때 생길 수 있다. GLIM에 대입하면 필요한 조건은 다음이다.

```text
어떤 GLIM transformation group G와 자연 next-choice 법칙 P에 대해
P(Y | h) = P(gY | gh) 또는 P(Y | h) = P(Y | gh)
```

이 조건이 자연자료에서 큰 질량으로 성립해야 canonical orbit sharing이 TOKEN permutation보다 적은 rule/sample을 쓴다.

## 후보 A — fixed GLIM-invariant predictor

초·중·종이나 획 변환 orbit 안에서 같은 predictive rule을 공유한다.

### 반례

component를 바꾸면 음절 identity와 lexical distribution이 일반적으로 바뀐다. GLIM30 random control, 707~713, static group/operator 계열에서 canonical geometry가 자연 미래분포 symmetry라는 증거가 없었다. 같은 orbit 공유는 필요한 lexical residual을 지운다.

판정: `REJECT_FALSE_INVARIANCE`.

## 후보 B — GLIM-equivariant relation operator

입력 component 변환에 따라 relation state와 output도 정해진 방식으로 함께 변환한다.

### 반례

equivariance law가 공급되면 compact rule이 가능하지만, 자연 의미관계의 변환법은 GLIM 조립규칙이 주지 않는다. 이를 corpus에서 학습하면 group/operator predictive state 또는 relation table이 되고, TOKEN은 고정 decode/encode 회로 뒤에서 같은 operator를 구현한다. 이는 688~692와 group/program 누산 실패축이다.

판정: `REJECT_OPERATOR_REENCODING`.

## 후보 C — predictive symmetry 자체를 self-discover

next-loss가 줄어드는 GLIM transformation subgroup을 찾아 그 orbit으로 address와 query를 동시에 만든다.

### 반례

일반 task에서 유효 invariant를 찾는 문제는 근사 경우에도 NP-hard한 계열이 존재한다. 더 근본적으로 후보 transformation의 동일 future law를 비교하려면 predictive distribution/table/vector/program search 중 하나가 먼저 필요하다. 즉 address birth를 해결하지 않고 같은 병목을 symmetry search 안으로 옮긴다.

판정: `REJECT_SYMMETRY_SEARCH__PREDICTIVE_QUOTIENT_OR_PROGRAM_SEARCH`.

## AIA가 준 실제 자연 symmetry의 크기

Cycle107 1M Z-only ablation에서 실제 이형태쌍 `를/을`, `는/은`, `가/이`는 발견됐다. 이것은 surface decoder symmetry의 양성이다. 그러나 미래 legal-choice 소유권은 다음이었다.

```text
TRUE overall gain       +0.000886 BPC
TRUE - SHUFFLE          +0.0000207 BPC
TRUE - TOKEN            +0.000470 BPC
TRUE-SHUFFLE CI low     -0.000136 BPC
```

즉 GLIM이 제공한 자연 symmetry는 surface 조립에는 유효하지만 일반 nonlocal predictive law의 큰 orbit sharing 근거가 아니다.

## 성공원리·근본·형식·공학 카드

```text
성공원리:
  known true invariance를 공유하면 표본과 circuit을 줄일 수 있다.

근본 구조:
  GLIM은 Hangul legality/component composition을 정확히 제공한다.

형식 계약:
  orbit sharing은 true equivariance일 때만 lossless 또는 controlled residual이다.

공학 경로:
  orbit 수만큼 rule/sample을 줄일 수 있으나 natural predictive orbit이 있어야 한다.

generic 부분:
  group invariance/equivariance와 invariant integration.

GLIM 고유분:
  natural future law가 canonical component transform과 정렬되는 부분만 해당.

미확인 주장:
  그런 nonlocal law가 5% 이상 존재하거나 +0.03 BPC ownership을 낸다는 증거.
```

## 결론

표본복잡도 분리는 표현이 compositional하다는 사실만으로 생기지 않는다. task가 그 composition의 symmetry를 실제로 가져야 한다. 현재 확인된 GLIM symmetry는 legal assembly와 좁은 형태교대이며, 일반 예측기관의 address/query를 만들 만큼 큰 nonlocal symmetry는 없다.

따라서 group, orbit, equivariance, invariant integration을 새 GLIM-P 이름으로 구현하지 않는다. 다음 증거원은 fixed code symmetry가 아니라 raw occurrence에서 **새 relation law를 생성하면서 동시에 반증 가능한 query를 내는 국소 학습규칙**이어야 한다.

## 1차 근거

- invariant가 제공하는 exact sample-complexity gain: https://papers.nips.cc/paper_files/paper/2023/file/adf5a38a2e2e7606fbfc3eff72998afa-Paper-Conference.pdf
- general network에서 invariant discovery의 난해성: https://proceedings.mlr.press/v76/ensign17a.html
