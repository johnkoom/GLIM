# Frozen TRAIN optimization diagnostic

B79 RESULT/AUDIT/MODELS/FIT_TRACES/EM40/기준은 변경하지 않는다. 마지막 TRUE 갱신 .22086893nat가 남아 최적해라고 해석할 수 없다. 새 fit·EVAL parsing/scoring·후보 채택·iteration 변경 없이 frozen TRAIN mixture의 concave 정규화 우도 gradient를 읽는다. 전체 objective와 copy-positive objective는 상수차이므로 tangent gap `max(gradient)-pi.dot(gradient)`는 simplex 최대개선의 상계다. 실제개선 하계/자연품질상계가 아니다. 사전 ε=.001의 단일 gradient-max 방향 TRAIN 목적 probe와 중앙차분 3방향만 검산한다. probe를 모델로 저장/적용하지 않는다. 같은 총120초·512MiB에서 child10초·256MiB, 입력/코드 POST_LOCK 보존. 결과로 기존 성능 판정을 바꾸지 않는다.

수치검산 수정: 최초 ε=1e-7 절대차분/<1e-5 오차가 작은π의 logprior 경계곡률을 고려하지 않아 실패했다. 최초3파일은post_v1, 실패WATCH_04는그대로보존한다. 수정은ε<=1e-7이며min(pi/|direction|)의1e-5로 제한하고, 두큰log목적값의빼기대신log1p비율로중앙차분을계산한다. 최초FD오차도기록한다. 모델·EVAL·score·probeε=.001·gradient는변경없음.
