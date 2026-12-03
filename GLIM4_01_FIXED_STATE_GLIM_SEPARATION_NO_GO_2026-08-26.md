# GLIM4-01 고정상태 GLIM 분리 종합감사

작성일: 2026-08-26  
상태: `WHOLE_HISTORY_REVIEW__NO_EXPERIMENT_OPENED`

## 판정

직전 Predictive Error Clock 실험과 이후 예측 논리상태 후보를 전체 계보에 다시 대조했다.
현재 계약을 만족하면서 자연 full-LM에서 matched TOKEN/SHUFFLE보다 보수적으로
`+0.10 BPC` 이상 좋아질 단일 후보는 없다. 따라서 새 코드·GPU·실험 번호를 열지 않는다.

## 정리 1 — 가역 GLIM 부호는 예측정보를 늘리지 않는다

문자 alphabet을 `A`, 복호 가능한 GLIM 부호를 `phi:A->B*`라 하자. GLIM 비트기계 `G`가
있으면 token 기계는 입력 `x`마다 고정 회로로 `phi(x)`를 만든 뒤 `G`의 전이를 그대로
실행할 수 있다. 반대로 GLIM bitstream은 고정 parser로 문자경계에서 복호한 뒤 임의의
token 기계를 실행할 수 있다.

따라서 고정 encoder/parser 비용까지 공정하게 허용한 두 계산계는 같은 조건부분포를
표현할 수 있다. GLIM 배열만으로 새로운 의미정보나 일정한 entropy-rate 이득이 생기지는
않는다. 가능한 차이는 다음뿐이다.

1. canonical 부분구조가 만드는 유한데이터 공유 편향
2. 학습에 없던 글자의 조립
3. 특정 하드웨어에서의 회로·메모리·전력 비용

random TOKEN 부호가 canonical 부호보다 큰 decoder를 요구한다는 사실은 회로 설명길이
차이이지, token 계산 전체에 대한 정보론적 불가능성은 아니다.

## 정리 2 — 고정상태와 임의 길이 과거의 삼분법

`M` bit 상태는 최대 `2^M`개 상태만 가진다. 임의 길이 history를 모두 구별할 수 없으므로
다음 셋 중 하나를 골라야 한다.

1. exact fixed state: 유한 예측동치류만 보존하는 DFA/Boolean machine
2. learned lossy state: recurrence/SSM/sketch/resonance로 과거를 압축
3. external address state: table/cache/pointer/KV처럼 기억량을 늘림

1은 `214/219`, Boolean recurrence, predictive quotient 계보와 같다. 2는 shared operator,
resonance, error clock에서 TOKEN/SHUFFLE도 같은 이득을 얻었다. 3은 GLIM4-01 장부와
episode pointer 계보이며 이번 고정상태 계약에서 제외된다. 이름을 바꿔도 이 삼분법은
피할 수 없다.

## 전체 증거 재분류

| 축 | 가장 강한 사실 | 근본 판정 |
|---|---|---|
| order64 실행 장부 | 100M `3.682599 BPC` | 작동하지만 약 `2.13 GiB`; 고정상태 아님 |
| 40M exact grammar | TRUE-TOKEN `+0.162807`, TRUE-SHUFFLE `+0.085502` | 두 대조군 보수 하한은 `0.10` 미달, 장부 의존 |
| fixed suffix/Boolean | COPY/XOR 또는 장거리 운반 실패 | 정확 주소 불변량 없음 |
| shared operator | COPY32 test `0.553824`, lag32 probe `0.606293` | 상태 운반 실패 |
| persistent resonance | TRUE unique `+0.107009`, TOKEN unique `+0.099865` | GLIM 고유분 `+0.007144`뿐 |
| error clock | TRUE `+0.478419`, SHUFFLE `+0.611811`, TOKEN `+0.706209` | 범용 예측오류 압축 |
| cache/pointer | 총이득은 커도 gain margin 약 `0.002` | 범용 복사·LSH |
| QOR output | GLIM 소유 `+0.00487` | 진짜지만 작은 출력 보정 |
| GRDC/TRDG | `+0.03208` / `+0.07402` | 같은 관계 사건이라 독립 합산 불가 |
| OOV 648/667 | 사건당 `+0.19607` / `+0.10776` | full-LM `+0.10`에 질량 `51.0%` / `92.8%` 필요 |

GLIM4-01의 합법 joint grammar와 canonical 코드 배치 효과는 실재한다. 그러나 그것은
장거리 의미상태의 선택·운반 문제를 해결하지 않는다.

## `+0.10 BPC` 하한 감사

등록식은 다음이다.

```text
보수적 전체 이득 = 적용질량 m * matched-control 사건당 이득 delta + 계산비 재투자 c
```

- 관계축의 현재 보수 하한은 독립성이 없는 `TRDG/GRDC` 중 큰 값 `0.07402`다.
- QOR `0.00487`을 더할 독립성 증거가 없다.
- OOV축은 사건 이득은 크지만 필요한 자연 적용질량이 없다.
- dense head 절약의 기존 낙관 환산은 약 `0.00158 BPC`, 11,172자 head를 전부 없애도
  약 `0.0081 BPC`다.
- 장부형 40M 자체도 두 대조군 중 작은 소유격차가 `0.085502 BPC`다.

따라서 현재 관측으로 `m*delta+c >= 0.10`을 보장할 수 없다.

## 새 후보 감사

고정 binary latch와 희소 Boolean 회로를 counterfactual replay로 고르는
`bitsliced program descent`를 검토했다. 이는 학습법만 바꾼
`214/219 predictive automaton + GLIM4 clause learner`로 환원된다. TRUE에만 작은
회로가 존재한다는 자연 자료 분리와 `+0.10 BPC` 하한이 없으므로 실험 전 기각한다.

## 다음 실험을 여는 유일한 조건

다음 후보는 구현 전에 모두 충족해야 한다.

1. 기존 DFA·dense recurrence·sketch·pointer·ledger로 환원되지 않는 새 상태변수
2. canonical GLIM에서만 작은 회로가 되고 TOKEN/SHUFFLE에는 안 되는 구성적 증명
3. train-only 자연 적용질량과 matched-control 차이로 계산한 `>=0.10 BPC` 보수 하한
4. fixed state에서 무엇을 정확히 보존하고 무엇을 버리는지 명시한 불변량
5. 합법 GLIM joint grammar를 통한 exact-normalized 출력

이 다섯 항이 채워질 때만 사전등록 하나, 실험 하나를 연다. 실패 뒤에는 다시 이 문서의
전체 계보로 돌아와 원인을 재분류한다. 현재 GPU 실행은 꽝 자동판매기 재가동이라 금지한다.

## 근거 파일

- `GLIM4_01_PREDICTIVE_ERROR_CLOCK_판정.md`
- `GLIM4_01_FIXED_STATE_THEORY_AUDIT_2026-08-26.md`
- `GLIM4_01_PREDICTIVE_LOGIC_STATE_LINEAGE_AUDIT_2026-08-26.md`
- `GLIM4_01_100M_스케일링_판정.md`
- `GLIM4_01_TRANSFORMER_MATCHED_SCALING_판정.md`
- `GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_10M_AUDIT.json`
- `GLIM4_01_SHARED_OPERATOR_CAUSAL_DECOMPOSITION_판정.md`
- `GLIM3_681_CLOSED_VOCAB_NO_GO_공학감사.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM3_688_GRDC_CONTEXT_AUDIT.json`
- `GLIM3_689_TRDG_AUDIT.json`
