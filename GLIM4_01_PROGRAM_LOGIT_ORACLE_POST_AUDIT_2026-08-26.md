# GLIM4-01 program-logit oracle 후 기본가설 재감사

작성일: 2026-08-26  
판정: `CLOSE_CLOSED_VOCAB_PROGRAM_HEAD_REPLACEMENT`

## oracle 결과

| 항목 | 결과 | 판정 |
|---|---:|---|
| full head | `4.346697 BPC` | 기준 |
| TRUE top-1024 branch | `5.543355 BPC` | `+1.196659`, 실패 |
| SHUFFLE top-1024 branch | `5.484368 BPC` | 기준 |
| SHUFFLE-TRUE | **`-0.058987 BPC`** | canonical 압축 소유권 반증 |
| retained parameter ratio | `9.164%` | 크기만 PASS |
| TRUE retained energy | `58.651%` | 부족 |
| SHUFFLE retained energy | `58.842%` | TRUE보다 높음 |

exact reconstruction 오차 `3.33e-16` 이하, Haar energy 오차 `1.21e-16` 이하, full-head
BPC 재현오차 0이었다. 실패 원인은 변환 버그가 아니라 learned lexical row가 canonical
GLIM tree에서 특별히 더 희소하지 않다는 것이다.

## CEPS 신호의 정체

CEPS TRUE가 SHUFFLE보다 `0.061624 BPC` 좋았던 사실은 유지된다. 그러나 그 신호는
봉인 flat head의 정적 lexical geometry를 압축하는 힘으로 이전되지 않았다. 즉 canonical
code 순서가 작은 sequential learner의 유한데이터 편향에는 도움을 줬지만, 강한 lexical
분포 자체를 10% program row로 보존하지는 못했다.

따라서 CEPS 소유신호를 `큰 head를 공짜로 압축할 수 있다`로 확대하면 틀리다.

## 기본가설 방향 재판정

이전 수정가설 중 다음은 유지된다.

```text
GLIM은 의미정보의 추가 원천이 아니라 실행 가능한 조립언어다.
장거리 predictive state는 별도 일반 sequence 문제다.
```

그러나 `program layer의 절약분을 predictive state에 재투자해 closed LM을 이긴다`는 경로는
현재 증거로 닫힌다.

- 문법 DAG는 legality를 압축하지만 lexical probability를 압축하지 못했다.
- factor/hybrid/CEPS/static wavelet까지 같은 결론이 반복됐다.
- 현재 GPU에서는 choice-program 직렬 실행도 flat parallel head보다 느렸다.

따라서 GLIM program layer의 검증 범위는 당분간 두 칸뿐이다.

1. exact legal generation
2. 학습에 없던 글자의 compositional input/output fallback

closed-vocabulary 의미성능을 Transformer 이상으로 올릴 새 힘은 program output이 아니라
**새 predictive-state 원리 자체**에서 나와야 한다. 그 원리가 generic이면 성능은 진짜여도
GLIM 소유라고 부르지 않는다. GLIM 소유가 되려면 canonical 구조가 그 state의 실제 회로·
데이터효율·open-world 일반화를 matched control보다 크게 줄인다는 별도 증명이 필요하다.

## 전체 실패사 기준 닫는 범위

- minimal grammar/CTW/PPM의 state·depth 조정
- sequential jamo/factor/hybrid head의 폭·순서·비율 조정
- CEPS hidden·층·학습률·choice embedding 조정
- branch coefficient K·wavelet/tree threshold 조정
- slow state를 동결하고 같은 program decoder를 다시 붙이는 실험

## 다음 자연실험 상태

현재 바로 열 후보는 없다. 다음 가설은 입력·출력 재부호화가 아니라, 전체 600~700번대가
아직 반증하지 않은 predictive-state 불변량을 먼저 구성해야 한다. 구성 전 GPU를 돌리면
또 숫자판 갈이므로 금지한다.

## 근거

- `GLIM4_01_CEPS_ONE_EXPERIMENT_AUDIT_20260826.json`
- `GLIM4_01_CEPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_01_PROGRAM_LOGIT_COMPRESSIBILITY_ORACLE_20260826.json`
- `GLIM3_674_PTAT_사전설계.md`
- `GLIM3_675_BRTL_판정.md`
- `GLIM3_676_MSETH_4X3_판정.md`
- `GLIM3_707_SPMJOC_판정.md`
- `GLIM_GACTM_CTW_판정.md`
