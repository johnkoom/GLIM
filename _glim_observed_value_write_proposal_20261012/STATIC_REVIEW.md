# Write-Credit 후보의 정적 검토와 수정

상태: PREPARED_NOT_AUTHORIZED. 모델 import·부품 실행·fit·자연 품질 채점은 모두 0이다.

레드팀 정적 검토에서는 forward 정규화에 대응하는 backward scaling, 같은 상태로 합쳐지는 action별 책임량, Read posterior, bits 손실의 /ln2, ridge 미분에 치명적 오류를 찾지 못했다. 이는 실제 실행 PASS가 아니다.

수정: watch의 종료 직후 시간 상한을 재확인하고 try/finally로 실행 중 자식의 종료·회수를 보장했다. 기존 8개 bias/status 좌표에 실제 canonical bit10의 현재·이전 관측 좌표 4개를 추가했다. 두 합성 fixture와 상한은 유지했다. Python 네 파일은 AST parsing으로 구문만 확인했다.

후속 수정: 경로 열거의 features/softmax 재사용을 제거하고 binary-text 특징 추출과 별도 확률 계산을 구현했다. 최종 상태 비교는 양쪽 상태 집합의 합집합을 사용해 한쪽에만 있는 상태도 검사한다. 실행으로 확인한 것은 아니다.

검사 한계: 독립 구현도 같은 명세를 따르며 고정 fixture에서만 비교한다. 12개 좌표 중앙차분은 전체 controller 또는 모든 gradient의 독립 증명이 아니다. 프로세스 감독 코드도 실제 실행으로 확인하지 않았다. supervisor 예외 시 자식은 정리되지만 WATCH 저장까지 보장하지 않으므로 START와 오류 출력도 확인해야 한다.

목표 연결: 이후 관측의 예측 오차를 이전 코드의 보존·교체 선택으로 전달하는 연결을 먼저 검산한다. 통과해도 관계를 배운 것은 아니다. 다음 단계는 learned Write와 고정/recency/COPY의 학습 대조이며, 그 이후 새 단어·문서 전체 예측과 구조 대조로 돌아가야 한다. 지금 검사는 범용 기억 부품이고 GLIM 비트 고유 이득을 증명하지 않는다.

기존 register 제한은 유지한다. 변경된 CONTRACT의 CPU 10초·128MiB·두 fixture·실행 1회 부품 진단에 대한 구체적 재개 승인을 받기 전에는 AUTHORIZATION/START를 만들지 않는다. 이전 A13 필드 반복 검사 승인은 종료되어 이 판으로 옮기지 않는다.

① 100%(4/4), ② 83%(5/6), ③~⑥ 0%·대기. 이번 진전은 검증 구현·계약의 결함 수정이며 예측·구조·총비용 성과는 없다.
