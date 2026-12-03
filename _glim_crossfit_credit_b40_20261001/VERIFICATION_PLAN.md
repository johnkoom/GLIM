# B40 남은 검산: 실행 전 계획

원래 B40 준비1.783566초, 자연 main52.098630초 뒤 audit는60초 상한에서 중지됐다. 원래120초 계약은 유지하며 자연 학습과 원래 감사를 재시작하지 않는다. stdout의14모델 검산과 완료하지 않은 UNDIR/종합검산을 구분한다. 원래 MODEL/RESULT/LOCK/teacher archive는 보존한다.

검산 코드의 병목은 IN/OUT에서 같은 source 조건과 target 관측의 N/T를 중복 집계하는 것이다. fast_moments는 이 정수N/관측합T만 공유하고 각 teacher의 b/b²는 별도 계산한다. source group 전체 byte를 key로 써 해시 충돌 동등성을 가정하지 않는다. 서로 다른 source 배열 범위에서는 cache를 비워 peak를 제한한다. 모르는 source/관측은 공유하지 않는다.

다음 작업은 **새 학습 없이 원래 B40 결과의 읽기 검증**이다. 후속 goal 작업의 검산 계약·총예산·코드·기존 MODEL/RESULT/INNER_SELECTION과 입력 hash를 VERIFICATION_LOCK에 고정한 뒤에만 audit_fast.py를 실행할 수 있다. 아직 이 계약/LOCK은 만들거나 실행하지 않았다. 이전120초 안에서 전부 통과했다고 보고하지 않는다.

정확성 확인은 자연 입력 없는 optimizer_smoke에서 masked6query·IN/OUT 두 부모의 N/G/H를 직접 집계식과 비교하고 cache alias·부호·관측 불일치 거부를 검사한다. 이는 자연 B40 전체 감사의 대용이 아니다.
