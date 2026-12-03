# GLIM4-02 예측 프로그램 생태계 사전 환원 감사

## 판정

`REJECT_BEFORE_CODE__FULL_INFORMATION_SELECTION_IS_EXPERT_MIXING_NOT_NEW_MEMORY`

## 후보

여러 GLIM Boolean 규칙이 각자 다음 joint 문자를 예측하고, 실제 정답의 log-loss로
전부 동시에 신용을 받아 잘 맞힌 규칙은 생존하고 나쁜 규칙은 소멸시키는 방식을 검토했다.
hard router 없이 선택되고 장거리 BPTT 없이 신용이 전달된다는 장점이 있다.

## 대수적 환원

규칙 `i`의 예측을 `p_i(y_t|h_t)`, 생존질량을 `w_i`라 하면

```text
p(y_t|h_t) = sum_i w_i p_i(y_t|h_t)
w_i <- w_i p_i(y_t|h_t) / p(y_t|h_t)
```

이다. 이는 log-loss Bayesian/exponential expert mixture다. 조건이 맞을 때만 활동하는
규칙은 sleeping/specialist expert이고, birth/prune/switch는 context-tree switching 또는
tracking mixture의 모델관리다. full-information credit은 선택기의 cold start를 없애지만,
어떤 예측 규칙을 만들어야 하는지와 각 규칙 안의 기억 문제는 해결하지 않는다.

## 기존 세 실패축으로의 환원

- 규칙이 고정크기 recurrent state면 기존 고정상태 압축 계열이다.
- 규칙이 현재 내용으로 과거를 고르면 attention/pointer/fast-weight 계열이다.
- 규칙이 관측 context별로 태어나면 CTW/PPM/LCC 장부 계열이다.

따라서 생존 가중치는 새 predictive state가 아니라 기존 predictor들을 섞는 상위층이다.

## GLIM 소유권 부재 근거

- `GLIM4_01_BIT_ANALOGICAL_TRANSPORT_100K.json`: canonical 관계의 successor 운반은
  calibration weight `0`.
- `GLIM3_690_WGPR_AUDIT.json`: GLIM word-program 재사용의 전체 heldout 적용질량
  `0.0034715`, SHUFFLE 대비 `0.000505`.
- `GLIM4_01_PROGRAM_LOGIT_COMPRESSIBILITY_ORACLE_20260826.json`: 강한 lexical head를
  canonical program tree로 압축하면 SHUFFLE이 TRUE보다 `0.058987 BPC` 우수.
- `GLIM4_01_RAW_CONTEXT_TREE_MIXER_10M.json`: 긴 context 전문가를 추가해도 TRUE는
  alpha `0`, gain `0`.

즉 GLIM 프로그램 후보집합이 작고 강하다는 전제가 현재 자연자료에서 성립하지 않는다.
전문가 혼합은 좋은 일반 학습도구일 수 있지만 GLIM용 새 사고기관은 아니다.

## 문헌 경계

- Soft-Bayes / log-loss expert mixture: https://proceedings.mlr.press/v76/orseau17a.html
- Skip Context Tree Switching: https://proceedings.mlr.press/v32/bellemare14.html

## 결정

코드·합성실험·GPU를 열지 않는다. 다음 후보는 선택기만 바꾸지 말고, GLIM program
layer가 개별 predictor의 상태·update·표본 수를 실제로 줄이는 구성적 불변량을 먼저 내야 한다.

