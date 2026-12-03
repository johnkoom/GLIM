# GLIM4-P/CBPD 1M -> 10M -> 50M 순차 판정

작성일: 2026-08-29  
최종판정: `KILL_CBPD_NATURAL_FAMILY__10M_50M_NOT_RUN`

## 실행 범위

- 물리 GPU: `NVIDIA GeForce RTX 3060 Ti`만 사용.
- Gate 0/1 뒤 자연 1M을 실행.
- 사전등록의 첫 실패 중단 규칙에 따라 10M과 50M은 실행하지 않음.

## 결과

### Gate 0 — 형식

- encode/decode failure `0`.
- leaf multiset exact.
- Compose 결합법칙 PASS.
- binding collision `0`.
- future intervention causality failure `0`.
- legal mass error `0.0`.
- raw-leaf provenance coverage `1.0`.

### Gate 1 — 합성

- TRUE exact `1.0`.
- NO_BIND `0.125`, EDGE_SHUFFLE `0.0`, ONE_HOP `0.0`.
- binding swap / edge deletion / leaf flip causal rate 모두 `1.0`.
- unseen GLIM component combination exact `1.0`.

### Gate 2 — 자연 1M

| 항목 | 결과 | 문턱 |
|---|---:|---:|
| 선택된 Predict template | `0 / 2,048` | 자연 proof가 존재해야 함 |
| test NO_PROOF BPC | `7.7612778412` | — |
| test CBPD_TRUE BPC | `7.7612778412` | — |
| proof gain | `0.000000` | `>=0.05` |
| EDGE_SHUFFLE gap | `0.000000` | `>=0.03` |
| LEAF_FLIP 제거율 | 산출 불가 | `>=80%` |
| nonlocal proof mass | `0.0%` | `>=5%` |

지원량 `>=256`인 template는 `430`개였지만 양의 train gain은 하나뿐이었다. 그 최선도
support `279`, gain `+0.801351 bits`로 MDL 문턱 약 `20.06 bits`에 크게 못 미쳤다.
전체 최선 `+5.422271 bits`도 support `178`이라 고정 최소지원량을 못 넘었다.

## 장점

- raw GLIM bit occurrence를 지우지 않는 형식, 명시적 binding, 2-hop composition은 실제로 작동했다.
- 합법출력, causality, provenance, strict reload가 모두 통과했다.
- corpus-growing context row는 `0`; 실행 종료 뒤 graph memory도 `0`이다.

## 단점과 원인

- 자연자료에는 합성시험의 명시적 relation marker에 해당하는 안정된 raw-bit 관계가 없었다.
- 따라서 `Bind -> Join -> Predict`는 보존기관으로는 맞지만 관계를 발견하는 예측기관이 되지 못했다.
- TOKEN_CODE 대비 `0.398056 BPC` 차이는 proof가 하나도 켜지지 않은 상태의 local GLIM-C
  부호 이득이다. GLIM-P/CBPD 소유권으로 계산하면 안 된다.
- mask, distance, MDL을 낮춰 살리는 것은 사전등록 뒤 튜닝이며 과거 Boolean relation-law
  실패축 반복이므로 금지한다.

## 결론

```text
형식·합성 mechanism: PASS
자연 1M predictive mechanism: FAIL
10M: NOT_RUN_BY_GATE
50M: NOT_RUN_BY_GATE
```

CBPD의 현재 자연예측 형태는 종료한다. 남는 성과는 GLIM-C 쪽의 정확한 bit-proof 실행 형식이며,
GLIM-P 일반 예측기관으로 승격할 근거는 없다.
