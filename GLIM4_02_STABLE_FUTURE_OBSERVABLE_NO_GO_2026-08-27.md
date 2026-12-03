# GLIM4-02 안정 미래관측량 계열 감사

작성일: 2026-08-27  
판정: `REJECT_SUCCESSOR_WALSH_RETRY__OPEN_LATENT_STRUCTURED_CREDIT_ONLY`

## 검토한 탈출구

현재 모델의 순간 경로승패 대신 원문 미래에서 직접 계산되는 표적을 상태에 주면 PCBR 이후의
0-credit 고정점을 피할 수 있다. 후보로 다음을 검토했다.

```text
고정 horizon 미래 GLIM frame
여러 horizon의 분리 lane
할인된 미래 GLIM component 점유율(successor feature)
미래 bit의 Walsh/XOR 고차 moment
미래분포의 predictive equivalence / Hankel state
```

표적 자체는 안정적이지만 새 알고리즘은 아니다.

## 중복 환원

- 고정·다중 horizon frame은 `GLIM3_37/38/252` 계보다.
- 미래 residual/error는 `220A`, `642`, GLIM4 predictive-error-clock 계보다.
- 미래동치·미래분포 상태는 `214/219/350Q/618`과 PSR/WFA 계보다.
- 할인 점유율은 successor representation이고, 상태를 미래 관측의 조건부 기대로 정의하는
  점에서 PSR의 제한된 좌표계다.
- Walsh/XOR moment를 충분히 늘리면 미래분포의 다른 기저표현이고, 작게 자르면 어떤
  moment를 버릴지 정하는 근거가 다시 필요하다. 기존 horizon lane의 충돌을 이름만 바꾼다.
- key를 최근 과거, value를 가까운 미래로 두면 Memory Mosaics/attention/fast-weight 계보다.

따라서 successor-Walsh 상태를 바로 코딩하면 `안정 표적`은 추가되지만, 기존 실패에서 없던
상태 불변량이나 자연 GLIM 소유 하한은 추가되지 않는다. GPU 실험은 열지 않는다.

## 남은 구조적 공백

PCBR의 근본 병목은 미래표적 부족만이 아니다. 자연판은 어떤 과거를 읽어야 하는지 latent
구조가 없었고 hard route는 자기교사 0점에 갇혔다. 다른 탈출구는 **한 경로를 먼저 고른 뒤
신용을 주지 않고, 가능한 구조 전체를 next-symbol likelihood에서 정확히 주변화**하는 것이다.

고정 벡터 상태가 아니라 push/pop으로 소멸 가능한 관계구조를 쓰면:

1. monotone 포화를 피한다.
2. top relation이 현재 읽을 문맥을 정한다.
3. 전체 구조경로에 likelihood credit를 보내 hard-router cold start를 피한다.
4. raw GLIM attribute를 stack frame에 보존해 미관측 조립을 유지한다.

이 범주는 weighted pushdown/attribute grammar 기반이므로 세계 최초 일반 원리는 아니다.
그러나 이 저장·신용 종류는 GLIM3/4에서 실행된 적이 없고, 과거 고정상태 감사에서 runtime
state 증가를 금지해 이론상 제외했던 축이다. 현재 활성 목표에는 고정상태 금지가 없으므로
그 배제 이유는 사라졌다.

## 다음 허용 범위

`GLIM Attribute-Stack Transducer (GAST)`의 합성 인과검증 한 번만 연다.

- 입력·stack attribute·출력은 canonical GLIM phase/bit program을 직접 쓴다.
- push/pop/query label은 주지 않고 전체 next-symbol joint loss로 작은 rule program을 고른다.
- train보다 깊은 nesting과 미관측 초중 조합에서 일반화해야 한다.
- TRUE/길이·빈도 일치 SHUFFLE/TOKEN, no-stack, FIFO 대조를 같은 비용으로 둔다.
- 통과해도 자연어 우위가 아니라 `latent LIFO relation + GLIM 조립` 작동만 인정한다.

## 문헌 경계

- PSR supervised future-state learning: https://proceedings.mlr.press/v48/sun16.html
- recurrent predictive-state networks: https://proceedings.mlr.press/v80/hefny18a.html
- successor features: https://jmlr.org/papers/v21/19-060.html
- nondeterministic stack RNN: https://aclanthology.org/2020.conll-1.41/
- weighted pushdown algorithms: https://aclanthology.org/2022.emnlp-main.656/

## 로컬 근거

- `GLIM3_37_LOCAL_MULTI_HORIZON_PREDICTIVE_MEANING.py`
- `GLIM3_38_LOCAL_HORIZON_LANE_PREDICTIVE_MEANING.py`
- `GLIM3_220A_FUTURE_RESIDUAL_SYNTHETIC_RESULTS.json`
- `GLIM3_252A_MULTI_HORIZON_PREDICTIVE_PROFILE_EXTERNAL4.py`
- `GLIM3_350Q_HANKEL_SOFT_PREDICTIVE_STATE_CEILING.py`
- `GLIM3_618_PREDICTIVE_EQUIVALENCE_AUTOMATON_LOCAL.py`
- `GLIM4_02_POST_PCBR_COUNTERFACTUAL_MARGINAL_CREDIT_AUDIT_2026-08-27.md`
- `GLIM4_01_POST_DHBA_NONMONOTONE_STATE_TRILEMMA_2026-08-26.md`
