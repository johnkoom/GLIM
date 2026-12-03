# GLIM4-P 연속 이론탐색 21차 — PAQ/CTW context mixer 환원

작성일: 2026-08-29  
상태: `CYCLE_21_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_21
```

## 후보

GLIM 실행비트 suffix마다 다음 비트 통계를 세고 여러 길이의 context predictor를 PAQ식으로
혼합한다. 입력부터 상태와 출력까지 비트라서 표면적으로는 GLIM-P 목표에 가장 가깝다.

## 이미 검증된 동일 계열

### Raw Context-Tree Mixer 10M

- TRUE selected alpha: `0.0`
- TRUE base 대비 gain: `0.0 BPC`
- SHUFFLE gain: `0.000407 BPC`
- TOKEN gain: `0.005777 BPC`
- tree drop: `61.45%`
- incremental state: `224 MiB`

TRUE의 긴 문맥은 선택되지 않았고 오히려 TOKEN 쪽이 더 큰 이득을 얻었다. 저장량을 늘리면
suffix별 장부를 키우는 것일 뿐 GLIM 관계 법칙이 생기지 않는다.

### Structural Event Context Tree 10M

- TRUE selected alpha: `0.0`
- TRUE gain: `0.0 BPC`
- 초·중·종 구조를 직접 실행했지만 긴 horizon 사용은 사실상 열리지 않았다.

### GACTM-CTW 1M

- TRUE: `5.553920 BPC`
- TOKEN bigram: `4.872297 BPC`
- canonical GLIM 신호는 있었지만 token bigram보다 `0.681623 BPC` 나빴다.

합법 suffix를 합친 문법상 최소상태는 예측상태가 아니었고, lexical history를 복원하면 다시
prefix/context 장부가 된다.

## 여섯 메커니즘 감사

- State: suffix별 count table
- Write: 관측된 context와 next bit count 증가
- Compose: 여러 suffix predictor의 확률 혼합
- Read: 다음 비트 count ratio
- Credit: context별 log-loss update
- LegalOutput: GLIM-C grammar projection 가능

형식은 완결되지만 관계의 birth/binding/reuse가 아니라 관측 문자열 주소를 저장한다. 상태 수는
새 문맥에 따라 늘며, 의미 일반화는 exact/hashed suffix 일치 범위에 제한된다.

## 판정

`BLOCKED_REPEAT__CONTEXT_LEDGER_ALREADY_FAILED_MATCHED_GATES`

PAQ mixer, CTW depth/weight, table 크기, 구조 event horizon 조정은 재실험하지 않는다. 다음
후보는 history 주소나 객체 slot을 늘리지 않고 비트 상태 사이의 재사용 가능한 상호작용 법칙을
학습해야 한다.
