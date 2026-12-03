# GLIM4 open-world predictive-state 공백 감사

작성일: 2026-08-26  
판정: `OPEN_ONE_NEW_STATE_BOUNDARY_CANDIDATE`

## closed-vocabulary 축 재판정

CEPS와 program-logit oracle은 문법 압축이 lexical probability 압축으로 이어지지 않음을
각각 자연학습과 봉인 head에서 확인했다. 따라서 GLIM program을 closed-vocabulary output
head 대신 쓰는 축은 닫는다.

## 아직 살아 있는 강한 증거

- 648 SOCC 40M·3시드: 학습에서 완전히 가린 OOV 입력에서 TRUE가 TOKEN/SHUFFLE보다
  generic `+0.19607`, ㅋ 계열 `+0.11572 BPC` 평균 우위.
- 667 ICPF 40M·3시드: 새 cold-start 문자에서 TRUE가 TOKEN/SHUFFLE보다
  `+0.10776/+0.09192 BPC` 평균 우위.

이는 closed-vocabulary 의미정보 추가가 아니라 **관측하지 않은 글자의 조립 가능한 상태입력**
이라는 GLIM 고유 슬롯이다.

## 기존 증거의 미완성 경계

648은 Transformer structural input에서 OOV 직후 한 target만 측정했다. 따라서 GLIM program이
predictive state에 들어간 것인지, 바로 다음 출력만 고친 국소 입력효과인지 분리되지 않았다.
655는 mLSTM에서 closed-vocabulary GLIM residual이 `+0.00201 BPC`뿐임을 보였지만 OOV
transition은 시험하지 않았다.

즉 다음 공백은 하나다.

```text
학습에 없던 GLIM program을 문자경계에서 한 번 실행한 결과가
generic persistent state에 들어가 여러 다음 예측까지 인과적으로 남는가?
```

## 새 후보: GOPS

`GOPS = GLIM Open Program State`

```text
z(x) = Compile_GLIM(phi(x))
h_t = GRU(h_(t-1), z(x_t))          # 문자당 정확히 한 번
p(y_(t+1)) = softmax(W h_t)
```

- Hangul 문자별 learned input row는 없다.
- unseen 문자도 같은 58-bit program compiler로 `z(x)`를 만든다.
- OOV에서는 `z_alpha=(1-alpha)z_UNK+alpha*z(x)`로 안전하게 연다.
- TRUE/TOKEN/빈도대 SHUFFLE는 같은 compiler·GRU·head·parameter를 쓴다.
- program layer는 state를 58회/choice마다 갱신하지 않고 문자경계에서 한 번만 넘긴다.

이는 648의 Transformer lag-1 입력효과와 700/701의 closed-vocabulary primitive operator를
반복하지 않는다. 새 변수는 **fresh OOV program이 persistent recurrent state에 남기는
1~8 step causal horizon**이다.

## 사전 자연시험 가능성

기존 604/666/667 holdout을 모두 제외하고도 train>=5, val>=16인 새 문자가 15개 초성군에서
각 9개 이상 남았다. 결과를 보지 않고 초성군별 9개를 골라 cal/dev/final `45/45/45`로
분리할 수 있다. final OOV 뒤 8개 target이 모두 known인 위치도 `4,474`개라 통계질량은
충분하다.

따라서 GOPS 후보 하나만 사전등록해 실행할 수 있다.

## 중복·주장 경계

- closed BPC 우위나 Transformer 전체 우위를 주장하지 않는다.
- lag-1만 좋고 lag4~8 인과효과가 없으면 predictive-state 결합 실패다.
- hidden·층·alpha grid 조정은 실패 뒤 반복하지 않는다.
- 통과 범위는 fresh unseen Hangul input의 multi-step next-known-character prediction이다.

## 근거

- `GLIM3_648_SOCC_판정.md`
- `GLIM3_667_ICPF_4X3_판정.md`
- `GLIM3_655_MLSTM_GIOA_판정.md`
- `GLIM4_01_CEPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_01_PROGRAM_LOGIT_ORACLE_POST_AUDIT_2026-08-26.md`
