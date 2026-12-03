# Frozen TRAIN optimization diagnostic

B79 RESULT/AUDIT/MODELS/FIT_TRACES/EM40/기준은 변경하지 않는다. 마지막 TRUE 갱신 .22086893nat가 남아 최적해라고 해석할 수 없다. 새 fit·EVAL parsing/scoring·후보 채택·iteration 변경 없이 frozen TRAIN mixture의 concave 정규화 우도 gradient를 읽는다. 전체 objective와 copy-positive objective는 상수차이므로 tangent gap `max(gradient)-pi.dot(gradient)`는 simplex 최대개선의 상계다. 실제개선 하계/자연품질상계가 아니다. 사전 ε=.001의 단일 gradient-max 방향 TRAIN 목적 probe와 ε=1e-7 중앙차분 3방향만 검산한다. probe를 모델로 저장/적용하지 않는다. 같은 총120초·512MiB에서 child10초·256MiB, 입력/코드 POST_LOCK 보존. 결과로 기존 성능 판정을 바꾸지 않는다.
