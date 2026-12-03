# 희소 posterior 전체 추론 개발 결과

NO_GAIN_IN_PRUNED_BELIEF_DEVELOPMENT_SCOPE

| controller / 입력 / 실행 | 전체 처리 초 | CPU 초 | BPC | 평균 support |
|---|---:|---:|---:|---:|
| NATIVE_GLIM_DENSE | 9.310 | 9.203 | 5.311103878 | 11.468 |
| NATIVE_GLIM_EXACT_ACTIVE | 7.760 | 7.656 | 5.311103878 | 11.468 |
| NATIVE_GLIM_PRUNE | 6.796 | 6.672 | 5.311575022 | 3.772 |
| NATIVE_PACKED_DENSE | 8.751 | 8.672 | 5.311103878 | 11.468 |
| NATIVE_PACKED_EXACT_ACTIVE | 7.231 | 7.141 | 5.311103878 | 11.468 |
| NATIVE_PACKED_PRUNE | 6.355 | 6.297 | 5.311575022 | 3.772 |
| NATIVE_INTEGER_DENSE | 8.887 | 8.766 | 5.311103878 | 11.468 |
| NATIVE_INTEGER_EXACT_ACTIVE | 7.198 | 7.109 | 5.311103878 | 11.468 |
| NATIVE_INTEGER_PRUNE | 6.308 | 6.234 | 5.311575022 | 3.772 |
| JAMO_GLIM_DENSE | 9.438 | 9.281 | 5.307401803 | 11.371 |
| JAMO_GLIM_EXACT_ACTIVE | 7.698 | 7.594 | 5.307401803 | 11.372 |
| JAMO_GLIM_PRUNE | 6.808 | 6.750 | 5.307968561 | 3.686 |
| JAMO_PACKED_DENSE | 8.930 | 8.797 | 5.307401803 | 11.371 |
| JAMO_PACKED_EXACT_ACTIVE | 7.216 | 7.109 | 5.307401803 | 11.372 |
| JAMO_PACKED_PRUNE | 6.372 | 6.266 | 5.307968561 | 3.686 |
| JAMO_INTEGER_DENSE | 8.892 | 8.828 | 5.307401803 | 11.371 |
| JAMO_INTEGER_EXACT_ACTIVE | 7.174 | 7.047 | 5.307401803 | 11.372 |
| JAMO_INTEGER_PRUNE | 6.456 | 6.344 | 5.307968561 | 3.686 |

주비교: JAMO controller·GLIM입력 PRUNE / JAMO_INTEGER_EXACT_ACTIVE, 경과비 0.9489, CPU비 0.9579.
PRUNE-FULL BPC차 {'NATIVE': {'point': 0.00047114350640588515, 'ci95': [7.997370308210622e-05, 0.0009506070240258001]}, 'JAMO': {'point': 0.0005667575856198633, 'ci95': [0.00014266979103313447, 0.001088740871343057]}}.
일반 알고리즘의 개발 이득과 native물리배치 추가 이득을 구분한다. 기존 학습θ는 동결했고 추론 파이프라인 비용이며 학습 포함 전체 비용이 아니다.
독립 dense29 참조가 같은 절단을 수행한 결과와 비교했다. FULL과 PRUNE의 수치 차이는 품질 평가 대상이며 정확동치라고 하지 않는다.
기존216문서 중88평가문서106147사건의 노출 개발 결과다. 개발양성이어도 미노출 확인·재현·사후 검토 전 획기적 결과가 아니다. 상시 GOAL은 묶음 종료로 완료하지 않는다.
사후 루미·레드팀 검토 완료. POSTREVIEW.md 및 TOTAL_COST.json 참조. 고정 epsilon 후보 종료, 상시 GOAL active 유지.

| 단계 | 상태 |
|---|---|
| ① | 기존 완료 판정 |
| ② | 구현2/2·효과0/2 |
| ③ | 대기 |
| ④ | 대기 |
| ⑤ | 대기 |
| ⑥ | 대기 |
전체달성률 산정불가.
