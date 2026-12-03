# 원문 연결 독립 감사 범위

2026-10-22 실행 전 기록. resource_output의 사전선정 TRAIN3문서와 seed1103의4개 제외fold prior를 사용한다. 4prior의 전체unigram은 각각 해당96훈련문서를 직접 집계해 확인한다. 대표3문서의 prior 원문확률은 원래case.records/compile_set과 dense29 참조로 전수 대조한다. 전체 parent/routecount의 독립 재학습 검증은 이번 범위가 아니다.

대표3문서의 전체event/EOS, 원문ID, 문서초기화를 확인한다. 비영고정θ의 FBF확률을 별도 Python dict 경로합산으로 전수 대조한다. 이 θ는 학습모델이 아니며 품질 점수는 공개·선정에 사용하지 않는다. 별도 경로합산은 실제 특징의rho를 입력으로 받으므로 특징 추출 독립감사는 별도 범위다.

경과300초·표집RSS1GiB·출력32MiB, 자식1개, 자연학습0, GPU/네트워크없음. supervisor로강제하고원시로그보존,자동재실행없음. 이번검증은새후보리허설이며봉인된분포기억audit재실행이아니다.
