# 전체 stream 연결 검증과 자연 개발 계약

판정: PASS_FULL_SYNTHETIC_STREAM_BINDING. 수정된 구간 학습기를 기존 bundle_fit bytecode에 연결해 같은 합성 FIT29/CHECK17기호의 학습5회·동결·저장·reload·전체 채점·문서 audit를 한번 실행했다. 이전 다섯 모델과 계수차이는0이다. 품질 문턱은 여전히 false다. 자연어 성공이나 단계②완료를 주장하지 않는다.

측정: child 총wall2.097초, 관측 peak79691776바이트, model144784바이트, score6602바이트. 준비/문서제외부모/관계group/다섯fit0.266초, 저장0.009초, reload0.008초, 전체query0.154초, 문서audit0.008초다. 수입시간 포함 child 총wall을 보고했으며 같은정보의 강한 실행 비용 대조와 전력은 측정하지 않았다. GLIM의 비용 우위라고 하지 않는다.

다음 자연 개발용 run_development.py/development_watch.py/DEVELOPMENT_CONTRACT.md를 준비했다. 기존 노출 A13/B13 NPZ의 hash만 이번에 확인했고 자연 loader는 실행하지 않았다. 개발 경로는 정적 구문 확인만 했으므로 모든 자연 입력의 실행 동작이 검증됐다고 하지 않는다. 별도 사용자 승인을 받은 뒤 기존 노출 자료의 단일 개발 판별을 수행한다. 새로운 보호 평가/자료/GPU/유료/봉인 해제는 포함하지 않는다.

자연 계약은 CPU child1/BLASthread1, 총wall600초/512MiB, artifact64MiB/log8MiB, fit5회, 단일seed/단일후보, 상한/실패 뒤 자동 재실행 없음이다. NATIVE가 R/FIXED/LAST/HAN/SHUFFLE 전체 원문 점수를0.002BPC 이상 개선하고 문서 재표집 강한 대조 이득 하한>0일 때만 개발 LIMITED_SIGNAL이다. JAMO 행별 bit 동일성도 검사한다. 시간/메모리 상한 위험은 계약에 명시했고, 상한은 품질 실패가 아니라 INCONCLUSIVE다.

성공이면 동결 후보의 미노출 단어군·문서 및 강한 표현 실행 비용 비교로 이동한다. 정상 완료 품질 문턱 미달이면 이번 관계 후보를 NO_GAIN_IN_SCOPE로 종료하고 같은 가중치/seed/ridge를 조금 고치는 반복을 하지 않는다. 전체GOAL은 계속 유지한다.

작성 중 합성 fixture의 비한국어 글자 오타를 실행 전에 고쳐 계약 문자열과 일치시켰다. 최종 코드/문서 검사를 수행했다. 실행된 입력은 기존 합성 문자열이며 그 INPUT_FREEZE를 보존한다.

| 순차 단계 | 상태 |
|---|---|
| ① 비트 입출력 | 100% (4/4) |
| ② 관계 학습·선택 | 83% (5/6), 현재 |
| ③ 통합 알고리즘 | 0%, 대기 |
| ④ 구조·연산 이점 | 0%, 대기 |
| ⑤ 일반 예측·확장성 | 0%, 대기 |
| ⑥ Transformer 초과 | 0%, 대기 |

달성률은 checklist이며 성능/성공 확률이 아니다. 자연 실행은 아직 미실행/승인 대기다.
