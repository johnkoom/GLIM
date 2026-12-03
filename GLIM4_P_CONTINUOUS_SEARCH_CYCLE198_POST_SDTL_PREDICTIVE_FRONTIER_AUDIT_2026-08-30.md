# GLIM4-P 연속탐색 Cycle 198 — SDTL 이후 예측 전선 재감사

날짜: 2026-08-30  
판정: `NO_NEW_PREDICTIVE_HYPOTHESIS__SDTL_SOLVES_LEDGER_COST_NOT_RELATION_ALGEBRA`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL·성공원인 잠금

```text
GOAL:
  GLIM 문자-비트와 합법 실행·조립을 끝까지 보존하면서
  동적 관계를 학습·보존·선택 읽는 일반 predictor를 찾는다.

보존할 성공원인:
  예측증거 보존, 주소/값 분리, query-selective Read, 다중 시간척도,
  relation-capacity 확장, joint legal output, 검증된 compiler 불변량.

이번 질문:
  SDTL/TVC가 바꾼 저장 경계가 과거에 닫힌 predictive-state 후보를 다시 여는가?
```

## 실제로 바뀐 것

- 100M exact LCC를 `504.18MB -> 105.33MB`로 줄였다.
- 4,131만 count pair와 overflow 382개를 reload 뒤 전수 exact 복원했다.
- full address+count Read p95는 `2.541us`였다.
- 따라서 64-bit key들을 독립 임의집합으로 본 Cycle92의 `40.14 bits/key` 하한은
  63-bit overlap stream에 그대로 적용할 수 없다.
- DSW는 1M에서 모든 bit event를 drop 없이 exact count로 쓰는 학습 Write를 보였다.

즉 `큰 비트장부는 반드시 raw key 배열만큼 커야 한다`는 공학 가정은 폐기한다.

## 바뀌지 않은 것

```text
Prediction:
  LCC의 exact suffix-count 확률함수와 BPC는 불변.

Meaning/query:
  현재 Read는 last-64 literal suffix의 exact membership/read다.
  distant entity/relation을 고르는 inverse query는 없다.

State growth:
  state는 corpus의 distinct context와 함께 증가한다.

Ownership:
  overlap topology와 TVC는 SHUFFLE/TOKEN에도 적용되는 generic backend다.
  Cycle188에서 TRUE topology bit/live-row는 controls보다 오히려 컸다.
```

따라서 SDTL은 `arbitrary set storage` 반론을 약화했지만, `raw relation birth`, `selective query`,
`shared predictive law` 병목은 건드리지 않았다.

## 후보 환원

| 후보 | 실제 상태 불변량 | 판정 |
|---|---|---|
| SDTL 이웃 count smoothing | suffix parent/backoff·CTW/PPM | Cycle21 반복 |
| future 분포가 비슷한 row 병합 | DMC state merge·predictive quotient·WFA | Cycle31/112 반복 |
| overlap graph를 따라 relation 전파 | co-occurrence graph·diffusion·posting query | relation edge/query 선행 |

최근 finite-state/state-tracking 문헌도 supplied permutation/action algebra를 associative scan으로
합성하거나 dense Transformer 내부에서 FSA를 추출한다. raw GLIM proper-part가 relation carrier를
출생시키는 새 Write/Read 법은 제공하지 않는다.

## 여섯 메커니즘 감사

```text
State:       succinct corpus-growing suffix-count graph
Write:       rolling 64-bit context와 next bit의 exact count
Compose:     shard count union/rebuild; bounded semantic-state Compose는 없음
Read:        exact literal suffix membership와 count posterior
Credit:      local next-bit likelihood
LegalOutput: GLIM-C legal branch projection 가능
```

형식은 A/LCC predictor로 완결됐지만 새 GLIM-P relation algebra는 아니다.

## 다음 비동형 증거

새 predictor 후보는 다음 중 하나를 train-only 자연자료에서 먼저 보여야 한다.

1. 같은 compressed state에서 canonical proper-part law가 matched SHUFFLE/TOKEN보다 heldout
   residual을 `>=0.03 BPC` 더 줄인다.
2. target·외부 schema 없이 past Write와 later query를 같은 주소로 보내며, literal suffix equality와
   다른 observable invariant가 있다.
3. `S(A++B)=Compose(S(A),S(B))`를 만족하는 corpus-row-sublinear discrete state가 있고,
   proper-part intervention이 state와 answer를 함께 바꾼다.

이 증거 없이 context depth·merge threshold·graph propagation을 실행하지 않는다.

## 판정

```text
맞음:
  GLIM bit 학습장부는 raw-key 배열보다 훨씬 작고 빠르게 만들 수 있다.
  SDTL 때문에 기존 arbitrary-set membership 하한을 LCC에 그대로 쓰면 틀린다.

틀림:
  장부 압축 성공이 곧 의미·장거리 예측법칙의 발견이라는 주장.
  SDTL 이웃을 smoothing하면 과거 CTW/DMC 실패와 다른 새 알고리즘이라는 주장.

미확인:
  count/address 자유도와 heldout prediction residual을 동시에 줄이는 GLIM 고유 law가 존재하는지.
```

다음 실행 가능한 공학 빈칸은 1M에서만 통과한 exact Write를 외부 bit-shard로 확장하는 것이다.
이는 예측법칙 후보가 아니라 A의 학습기·장부 파이프라인 완성 여부만 판정한다.

## 외부 근거

- Li, Guo & Andreas, `(How) Do Language Models Track State?`, ICML 2025:
  https://proceedings.mlr.press/v267/li25r.html
- Zhang et al., `Finite State Automata Inside Transformers with Chain-of-Thought`, ACL 2025:
  https://aclanthology.org/2025.acl-long.668/
- Mayr et al., `A Congruence-based Approach to Active Automata Learning from Neural Language Models`, 2023:
  https://proceedings.mlr.press/v217/mayr23a.html
