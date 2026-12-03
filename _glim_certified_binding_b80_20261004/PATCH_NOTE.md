# B80 실패 분기 수정 기록

실제 실행된 run.py, LOCK.json, 모델, RESULT.json, AUDIT.json은 불변으로 보존했다. 실제 실행에서는 여섯 모델 모두 TRAIN 인증에 성공했으므로 아래 오류는 측정값에 영향을 주지 않았다.

레드팀은 누적 update 한도 때문에 JAMO가 TRUE보다 덜 학습된 미인증 상태에서도 두 모델 동일성 assertion이 먼저 실행되는 오류를 찾았다. 별도 run_v2.py에서 미인증 결과 저장과 종료를 먼저 처리하고, 모두 인증된 경우에만 동일성 assertion을 실행하게 바꿨다. run_v2.py는 자연 데이터 학습·평가에 실행하지 않았다. 원래 실행의 출처는 run.py와 LOCK.json이다. 수정본의 출처는 PATCH_LOCK.json이다.

failure_path_test.py는 원본과 수정본에서 certified 계산부터 첫 EVAL 읽기 직전까지의 실제 AST 구문을 추출해 실행했다. 원본 미인증·불일치 오류를 재현하고, 수정본 미인증·불일치의 INCONCLUSIVE_OPTIMIZATION 종료, 인증·일치의 EVAL 경계 도달, 인증·불일치의 거부를 확인했다. 실제 EVAL 읽기는 하지 않았다. 전체 학습 재현이나 모든 실패 상황의 검증이라고 주장하지 않는다.

회귀 첫 시도는 NumPy thread 제한 누락으로 256MiB watchdog에 걸렸다. WATCH_04와 failure_path_test_v1.py/PATCH_LOCK_v1.json을 보존했다. 본 계약과 같은 thread1을 설정한 두 번째 시도 WATCH_05는 같은 10초/256MiB 제한에서 PASS다. 시간·메모리 한도를 늘리지 않았다. 원래 자연 실행과 감사는 재실행하지 않았다.
