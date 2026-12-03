# B40 후속 읽기 검산 계약

2026-10-01. 계속 진행 중인 GLIM goal의 별도 검산 작업. 원래 자연 실험의 감사는60초 상한에서 중지되었고 그 종료 기록·원래120초 계약을 보존한다. 이번 비용을 원래120초 안의 완료로 표현하지 않는다.

LM 연결: 단계②에서 GLIM 부분구조 조건을 문서 밖 부모의 오차로 배우는 B40의 자연 이득 판정을 검증한다. 새 학습/후보/계수/분할/성공 문턱은 추가하거나 변경하지 않는다. frozen MODEL/RESULT/INNER_SELECTION/teacher archive를 독립 Unicode Counter와 문자열 source에서 재구성하여 확인한다.

범위: 원래 두protocol×8모델의 전체 적격 moment/rank/선택/refit/CAL/DEV/CI/quality gate,문서 제외,72개 공동분포,teacher 및 cache 비용. 이전14모델 로그도 유지하며 빠른 검산은 전체 결과를 다시 검증한다. paired audit에서 동일 N/T만 공유하고 teacher의 b/b²는 따로 집계한다. 원래 core 학습 코드는 사용하지 않는다.

CPU child 합계60초,512MiB,thread1. 별도 watchdog과 종료 로그를 사용한다. 코드·원래 입력·결과·계약 hash를 잠그고 실행한다. 한도에 닿으면 종료·보존한다. 코드 불일치는 PASS로 덮지 않는다. 전체 독립 감사와 frozen 결과 hash binding이 모두 통과할 때만 전체 PASS를 기록한다.

원래 학습 MODEL/RESULT,PARTIAL/WATCH/LOCK은 수정하지 않는다. 추가 검산의 AUDIT/FAST_AUDIT과 별도 WATCH를 새 증거로 보존하고 최종 보고에서 원래 비용+이번 비용을 합산한다. 최종 HOLDOUT/봉인 Writer/외부 pretrained/GPU는 사용하지 않는다.
