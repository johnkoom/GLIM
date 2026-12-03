# GLIM4-P 연속 이론탐색 59차 — legible logic 성공원인 환원

작성일: 2026-08-29  
상태: `LOGIC_DETECTORS_VALID__RELATION_WRITE_REMAINS_ATTENTION_OWNED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_59
```

## 새 외부 양성

2026 `Explicit Fuzzy Logic in the Feed-Forward Layer`는 Transformer FFN의 일부를
`A*B`, `A*(1-B)`와 learned-decay sequence quantifier로 바꾸고 125M OpenWebText에서
기준 GELU 모델과 비슷한 perplexity를 보고했다. 비교급·수동태·부정극성 표현 뒤의
`than/by/nor` 같은 grammatical licensing detector도 확인했다.

후속 `Legible-by-Construction: Attention and End-to-End Transformers`는 Boolean value
intersection/difference를 attention에 넣고 기준 LM과 비슷한 품질을 보고했다.

## 원문 상세검증

후속 논문의 제한 범위는 더 좁다.

- Boolean 제약은 value 내용에 걸리지만 query, key, attention map, output projection,
  residual stream은 표준 dense Transformer로 남는다.
- 저자들이 강조한 원리는 읽을 detector는 제한해도 쓰기 경로는 자유롭게 두는 것이다.
  output을 고정 vocabulary 방향으로 제한한 대조는 문맥과 무관한 unigram 쪽으로 붕괴했다.
- Boolean value 연산은 같은 위치의 feature conjunction/difference다. 논문은 cross-position
  relational binding을 별도 메커니즘으로 명시하고 이번 연구 범위에서 다루지 않았다.
- end-to-end parity는 125M 한 규모의 single-seed 결과이므로 규모법칙이나 안정성 증거가 아니다.

따라서 이 논문은 `읽기 predicate의 가독성`만 양성으로 만든다. GLIM-P에 필요한
`raw GLIM literal을 관계내용으로 쓰고 역질의하는 연산`은 제공하지 않는다.

## 성공원인

```text
읽는 detector를 명시적 논리형으로 제한하는 것 자체는 품질을 반드시 죽이지 않는다.
짧은 존재/비율 기억은 grammatical licensing의 실제 자연 신호를 운반할 수 있다.
```

이는 GLIM literal lineage가 있는 predictor가 원리상 학습 불가능하다는 주장을 반박한다.

## 여섯 메커니즘 환원

- `State`: bounded fuzzy detector와 decay quantifier + Transformer hidden/KV.
- `Write`: attention value/output projection이 unconstrained dense content를 쓴다.
- `Compose`: local intersection/difference와 quantifier recurrence.
- `Read`: attention routing과 free output projection.
- `Credit`: ordinary next-token gradient + selectivity regularizer.
- `LegalOutput`: vocabulary projection이며 GLIM-C가 아니다.

논문이 직접 밝힌 load-bearing 조건은 detector가 무엇을 찾는지는 제한하되, 무엇을 쓰는지는
자유롭게 두는 것이다. 따라서 보고된 품질은 Boolean logic만의 결과가 아니다.

## GLIM 후보가 아닌 이유

1. attention KV가 context-growing relation memory를 계속 소유한다.
2. fully Boolean FFN은 학습 중 diverge하여 전면 이산 predictor의 양성이 아니다.
3. sequence quantifier의 median half-life는 약 1.5 token이고 latch unit은 0개라 동적 장거리
   address-value binding의 증거가 아니다.
4. quantifier만 떼면 55차의 bounded recurrent logic state이며 inverse content query가 없다.

## 판정

`POSITIVE_SUCCESS_PRINCIPLE__NO_NEW_GLIM_WRITE_MECHANISM`.

앞으로 detector를 Boolean으로 만들었다는 이유만으로 후보를 열지 않는다. 새 후보는
`unconstrained dense write/KV`가 하던 일을 GLIM literal lineage가 남는 비동형 연산으로
대체해야 한다.

## 문헌

- https://arxiv.org/abs/2606.31845
- https://arxiv.org/abs/2607.04319

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE55_RECURRENT_LOGIC_GATE_UPDATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE58_LEFT_INVERSE_BINDING_INFORMATION_BOUND_2026-08-29.md`
