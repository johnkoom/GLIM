# GLIM4-01 대 Transformer 동일 corpus 스케일링 판정

## 결론

**MIXED_CONTEXT_DEPENDENT**

- 64문자 문맥 Transformer는 40M에서 GLIM4-01을 `0.331739 BPC` 이겼다.
- 약 2문자 문맥 Transformer는 40M에서 GLIM4-01에 `0.293624 BPC` 졌다.
- 따라서 Transformer 몸통 자체가 GLIM4-01보다 무조건 우월한 것이 아니다.
  현재 GLIM4-01의 패인은 직접 비트흐름 원리가 아니라 **최근 64비트 밖의 장거리 관계를
  읽는 장치가 없는 것**이다.

## 봉인 비교

같은 `glim_61_corpus_cache_50m.npz`, 같은 train-prefix 1회 노출, 같은 validation,
같은 합법 출력 11,185자, 같은 linspace 1,024 위치를 사용했다. Transformer는 외부
pretrained model/weight/embedding/teacher 없이 D256, 6층, 8헤드, FF1024로 학습했다.
각 문맥 lane은 seed `40101`, `40102` 두 번 실행했고 GPU도 서로 바꿨다.

| train chars | GLIM4-01 | Transformer T64 mean | Transformer T2 mean |
|---:|---:|---:|---:|
| 100K | 6.326414 | 9.765221 | 9.663928 |
| 400K | 5.421521 | 6.075146 | 5.796024 |
| 1M | 4.982767 | 5.312048 | 5.032207 |
| 2M | 4.796816 | 5.040094 | 4.871383 |
| 4M | 4.540922 | 4.440043 | 4.551599 |
| 10M | 4.204930 | 3.977191 | 4.342205 |
| 40M | **3.824234** | **3.492495 ± 0.008764** | **4.117858 ± 0.013352** |

4M→40M BPC/log10(data) 기울기는 GLIM4-01 `-0.709871`, T64 `-0.936034`,
T2 `-0.428803`이다. 긴 문맥을 허용한 T64만 GLIM보다 더 가파르게 개선됐다.

## 공학 판정

| 항목 | GLIM4-01 | T64 | T2 |
|---|---:|---:|---:|
| checkpoint | 737,155,368 B | 41,889,527 B | 41,826,039 B |
| Transformer params | - | 7,604,992 | 7,589,120 |
| 같은 1,024 위치 평가 | 161.640 s | 0.052 s 평균 | 0.013 s 평균 |

GLIM4-01은 T2보다 BPC는 좋지만 checkpoint가 약 `17.6배` 크고 현재 exact grammar
projection이 수천 배 느리다. 따라서 **단거리 알고리즘 승리**이지 실용 시스템 승리는
아니다. 반대로 T64의 승리는 더 긴 입력 시야를 쓴 승리이므로 직접 비트흐름 원리의
기각도 아니다.

## 다음 발명축

GLIM4-01의 최근 64비트 엔진은 유지하고, 문자 벡터 몸통으로 돌아가지 않은 채 장거리
비트흐름 관계를 압축·호출하는 계층이 필요하다. 단순 order128/256 확대는 이미 실패했으므로
고정 suffix 확대가 아니라 선택적 다중시간 비트주소 기억이 다음 핵심 문제다.

## 감사

- 네 번 모두 strict checkpoint load, finite, 동일 합법 출력어휘, 단일 corpus pass 통과.
- cache SHA와 sample-position SHA가 전 실행에서 동일.
- validation 값은 같은 cache 200K slice다. GLIM 결과는 `int64`, Transformer 결과는
  `int32` 바이트 SHA를 기록해 해시 문자열만 달랐고 V2 집계에서 dtype별 원본 SHA로 재검증했다.
- `GLIM4_01_TRANSFORMER_MATCHED_SCALING_RESULTS.json`은 위 dtype 차이를 내용 불일치로
  취급한 실패 감사본이다. 최종 권위본은 `_V2.json`이다.
- T2의 2문자는 평균 `64/31.56 ≈ 2.03자` 통제이며 가변 길이 GLIM과 완전 동일한
  정보량은 아니다.
- 한 Transformer 구조·두 seed 결과이므로 범용 scaling law나 Transformer 전체에 대한
  승패로 확대하지 않는다.

