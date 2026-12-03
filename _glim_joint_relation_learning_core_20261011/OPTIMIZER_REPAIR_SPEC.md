# 학습 core의 다음 구현 수정

현재 실행은 INCONCLUSIVE_OPTIMIZER_CERTIFICATE로 종료한다. optimizer_success 두 개가 true여도 convex box gap 관문이 실패했으므로 PASS로 바꾸지 않는다. 당시 계수·목적·gap수치는 저장되지 않았고 종료 프로세스의 값을 복구했다고 주장하지 않는다.

확인된 구현 문제는 진단 보존 순서다. check.py는 fit2개를 수행한 뒤 관문을 검사하고, 모두 통과해야 MODEL/RESULT를 저장한다. 그래서 certificate 실패 때 필요한 수치가 사라졌다. 다음 실행 코드에서는 각 fit 직후 결과를 별도 저장하고 원본을 고정한 다음 검증해야 한다. 실패 수치도 보존한다.

최적화 원인은 미확인이다. 전체 목적에 큰 theta-independent R상수가 들어 있으며 상대 목적 감소에 의한 종료와 gradient certificate의 기준이 다를 수 있다. 실제 종료 reason/gradient/gap가 없으므로 이것을 이번 실패의 확정 원인으로 삼지 않는다.

다음 수정은 동일 R/72관측/12관계/ridge1/bound2를 유지하며 목적의 theta-dependent 부분과 전체 NLL을 구분해 기록한다. gradient와 box gap을 주 종료 기준으로 사용할 수 있는 convex solver를 준비한다. 종료 reason·평가수·반복수·box gap·최대 gradient·경계 좌표를 모두 저장한다. 데이터·관계·ridge·bounds·통과 문턱을 결과에 맞춰 바꾸지 않는다. 기존 실패 소스/START/로그/판정을 보존하며 현재 코드를 자동 재실행하지 않는다.

이 수정은 새 언어 가설이나 새로운 성능 결과가 아니다. 자연 driver 준비는 certificate를 만족하는 학습 core와 기록 보존이 갖춰진 뒤 진행한다. 현재 준비 문서만으로 자연 실행하지 않는다.
