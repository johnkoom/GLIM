# B137 시간 중단 후 부분 검산

본 실행은 30초 TIME_LIMIT에서 끝났다. 저장된 학습 후보와 MODELFREEZE만 남았고 확인 예측·점수는 없다. 본 실행의 재실행은 하지 않는다.

남은 감사30초와 실패 포함 총60초 안에서 독립 Unicode·Counter로 PROP 후보 탐색·선택·동결 count와 고정 SOURCE count만 검사한다. 기존 전체 감사 코드는 보존하고 부분 감사 코드를 추가한다. 확인자료의 모델 확률·품질·dense 전수 감사는 수행하지 않는다. 부분 검산이 통과해도 자연 품질 판정은 INCONCLUSIVE_EXECUTION_BUDGET이다.
