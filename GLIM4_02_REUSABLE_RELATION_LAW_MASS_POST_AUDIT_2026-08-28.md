# GLIM4-02 재사용 관계법칙 질량 감사 후 전체 재감사

작성일: 2026-08-28  
판정: `FAIL_LARGE_CANONICAL_LAW_MASS__CLOSE_BOOSTED_BOOLEAN_RELATION_LAW_AS_CORE_BRAIN`

## 결과

모든 계산식과 입력 SHA는 통과했지만 과학 문턱 5개는 전부 실패했다.

| 학습량 | TRUE 선택당 BPC 우위 | 전체 문자 우위 중 실제 predictor 몫 | relation 이득 중 canonical 몫 |
|---:|---:|---:|---:|
| 25K | `-0.003494` | `-28.89%` | `92.46%`지만 절대값 `0.001962` |
| 100K | `+0.001711` | `10.15%` | `42.49%` |
| 400K | `+0.003904` | `21.07%` | `24.97%` |
| 1M | `+0.002003` | `12.34%` | `7.94%` |

1M의 TRUE-vs-SHUFFLE 문자 BPC 차이 `0.213112` 중 `0.186812`는 글자당 선택비트 수
차이였고, 실제 예측법 차이는 `0.026300`뿐이었다. relation lane 자체는 TRUE
`0.026715`, SHUFFLE `0.024593 choice-BPC`를 얻어 대부분이 generic Boolean tree 학습이었다.
canonical 고유분은 `0.002122`였다.

## 근본 판정

과거에 크게 보인 TRUE 우위는 대부분 canonical code placement와 합법 문법의 이득이었다.
이는 GLIM의 진짜 장점이지만, 여러 의미관계를 소수 법칙으로 압축한다는 증거는 아니다.
데이터가 늘자 relation learner는 TRUE와 SHUFFLE 양쪽에서 같이 좋아졌고 canonical 몫은
오히려 `7.94%`까지 줄었다.

따라서 boosted tree의 깊이·개수·round를 늘려도 BITPS의 binding/capacity 문제를 해결할
자연 법칙이 생긴다는 근거가 없다.

## 세 번의 같은 차단 뒤 기본가설 재판

1. `BITPS`: 여러 관계를 더하자 binding이 사라졌다.
2. `Möbius-Dual`: 겹침은 지울 수 있으나 RLS rank 이상 관계는 보존하지 못했다.
3. `Reusable Law Mass`: canonical GLIM이 관계 수를 크게 줄여 줄 것이라는 자연자료 근거가
   나오지 않았다.

같은 막힘은 다음이다.

```text
GLIM 글자구조가 자연어의 의미관계 공간까지 크게 압축한다는 가정
```

이 가정은 현재 자연자료 근거로 유지할 수 없다. GLIM은 합법 실행과 조립을 압축하지만,
의미관계 자체를 크게 줄이지는 않았다.

## 수정된 기본가설

```text
사고기관은 말뭉치에서 predictive law를 배우는 일반 문제다.
GLIM은 그 기관이 실행할 입력·출력 문법과 조립 공유를 정확히 제공한다.
둘의 이득은 따로 판정하고 마지막에 결합한다.
```

따라서 다음 발명은 GLIM 모양을 의미법칙으로 다시 가정하면 안 된다. 모델 가중치가 재사용
법칙을 배우고, 실행상태는 필요한 현재 문맥만 유지하는 새 predictive dynamics여야 한다.
그 원리가 generic이면 generic이라고 기록하고, GLIM 소유분은 합법 실행·조립 일반화에서만
따로 증명한다.

## 닫는 범위

- Boosted Relation Laws의 tree 수·깊이·round 조정.
- canonical code-length 우위를 semantic relation 우위로 계산.
- 선택당 BPC 대조 없이 문자 BPC 격차만으로 GLIM 관계법칙을 주장.

## 다음 허가문

다음 후보는 runtime 관계장부가 아니라 **가중치에 재사용 predictive law를 축적하는 상태식**을
제시해야 한다. 동시에 기존 RNN/RWKV/SSM/Boolean circuit와 다른 보존 불변량이 없으면 코드
전에 폐기한다.
