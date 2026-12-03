# B46 source-query 공유계수 CPU 결과

2026-10-01 · PASS_COMPONENT / 독립 AUDIT PASS. goal 활성.

LM 인과 경로는 과거 글림 frame + 현재 질의 frame → 같은 비트의 관계 → 문맥별 보정부호 반전 → 계수 중복 감소 → 자연어 품질/총비용 검증이다. 이번에는 제공한 predicate/law에서 공유계수와 합법 Read 연결만 검증했다.

## 확인된 결과

실제 canonical 가/거 bit29를 packed XOR/shift/mask로 읽었다. source와 query 전체값은 FIT/SELECT에서 겹치지 않지만, 조건과 90/10 합성 law는 제공됐다. FIT20,000/SELECT8,000 관측이다.

| 대조 | 사전 판정 | 실제 선택 |
|---|---|---|
| RELATION | source/query 단독으로 못 푸는 반전 | RELATION_SIGN |
| SOURCE_ONLY | 과거 값만 필요 | SOURCE_SIGN |
| QUERY_ONLY | 현재 값만 필요 | QUERY_SIGN |
| NULL | 관계 없음 | NONE |
| KNOWN | 기존 부모가 이미 설명 | NONE |

RELATION 공유1계수와 자유4계수의 전체11172음절 예측 차이는 **0**이다. 둘의 SELECT gain은 3230.315303bit로 같고 비용은 34.315618 / 47.018368bit, 차이 12.702750bit다. 같은 predicate 주소/프로그램header는 두 모델 모두 한 번만 과금했다. 계수 float payload 8/32byte이며 공통 codec/입력/ledger/임시공간까지 4배 절감됐다는 뜻은 아니다.

root+child nested 경로합 오차 5.13e-16, 독립 구현 최대 확률 오차 8.13e-20. 전체 음절 양수/한글질량.98와 바깥 집계범주.02, 점조회, 0계수/무효입력 parent 복귀, 빈query의 알려진 경계값0, 한쪽bitflip의 부호반전/두쪽flip불변, 고정부모 G/H/N Compose를 검산했다. audit는 main/helper를 import하지 않고 문자열bit·직접count·독립 비용·leafmask를 사용했다. 바깥 .02는 범주이며 전체Unicode 모델의 완성을 주장하지 않는다.

## 비용과 한계

main 3.717766초 + audit 0.502143초 = **4.219909초/30초**. peak 75,669,504byte/256MiB, 공통codec archive 2,280,263byte. 확률archive/결과JSON/실제메모리는 별도파일로 남겼다. GPU/자연FIT/CAL/DEV/HOLDOUT/외부모델/봉인실험 미사용.

공유 규칙의 실행 가능성은 맞음. 자연어 이득, 실제 속도 우위, GLIM 고유 발명은 미확인. 강한 law에서 ±1 clip으로 같은 예측이 된 것이므로 모든 일반 분포에서 자유4와 동등하다는 주장이 아니다. XOR 상호작용/계수묶기는 알려진 원리다.

다음 B47은 원래 자연 innerFIT/SELECT·RECENT 부모·16Fork에서 사전 고정한 same-coordinate 관계가 비용을 넘는지를 입력대조/자유4와 전수 비교한다. 자연 후보가 나오기 전 CAL/DEV를 다시 열지 않는다.

| 순차 단계 | 달성율 | 상태 |
|---|---:|---|
| ① 비트 입출력 | 100% (4/4) | 완료 |
| ② 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ 통합 알고리즘 | 0% | 대기 |
| ④ 구조·연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장성 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |

목표완성도0%. 비율은 checklist 완료 비율이며 성공 확률이 아니다. 근거: `_glim_source_query_shared_b46_20261001/LOCK.json`, `RESULT.json`, `AUDIT.json`, `PROBABILITIES.npz`, WATCH 원본.
