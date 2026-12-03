# GLIM GPU 버스 사고분석 — 2026-08-21

## DEBUG REPORT

```text
Symptom:    131_window가 step 2600 뒤 traceback·결과 JSON 없이 사라졌고,
            큐에는 131/132가 동시에 running으로 남은 채 실제로는 합의 밖 634가 돌았다.

Root cause: (1) 옛 claim은 실행기가 아니라 수명이 짧은 glim_gpu_cli.py 자신의 PID를
                락에 기록했고, claimed job의 스크립트와 실제 실행 파일을 묶지 않았다.
            (2) 131은 Cursor 에이전트 임시 터미널의 자식으로 실행됐다. 00:57:56 시작,
                마지막 출력 01:26:53(step 2600), 약 29분 뒤 프로세스와 부모가 무음
                소멸했다. Windows 오류·OOM·Python traceback은 없었다. 정확한 종료
                신호는 기록되지 않아 임시 터미널 수명 원인은 높은 확률의 운영 진단이다.

Fix:        glim_gpu_cli.py가 큐에 등록된 정확한 스크립트를 직접 독립 실행하고 실제
            학습 PID·stdout·stderr를 기록하게 변경했다. 실제 PID/명령행 대조,
            미등록 GLIM trainer 탐지, 유령 running/lock 정리, 원자적 큐 저장,
            동시 start 잠금을 추가했다. claim은 거부한다.

Evidence:   test_glim_gpu_cli.py 4/4 PASS.
            claimed 132와 실제 634의 스크립트 바꿔치기 검사가 PASS했다.
            새 status가 재등장한 634 PID 25496을 BUS_VIOLATION으로 즉시 적발했다.
            634를 종료한 뒤 status exit 0, trainers=[]를 확인했다.
            131 재판은 버스가 실제 PID 37692와 정확한
            GLIM_130_WINDOW_RELATION_LOCAL.py를 묶어 실행했고 CUDA self-test PASS,
            GPU 97%, VRAM 7031MiB로 정상 진입했다.

Status:     DONE_WITH_CONCERNS
            버스 결함은 수정·회귀검증 완료. 131 독립 실행이 이전 약 30분 경계를 넘어
            살아 있는지는 본판 진행으로 최종 확인한다. 버스 밖 직접 Python 실행은
            탐지하지만 운영체제 수준에서 강제 차단하지는 않는다.
```

## 수정 위치

- `glim_gpu_cli.py:108` 실제 PID와 큐 스크립트 일치 검사
- `glim_gpu_cli.py:117` 미등록 GLIM 학습 프로세스 탐지
- `glim_gpu_cli.py:183` 유령 락·running 회수
- `glim_gpu_cli.py:237` 큐의 정확한 스크립트 독립 실행
- `glim_gpu_cli.py:387` 옛 claim 폐기
- `test_glim_gpu_cli.py:32` 스크립트 바꿔치기 회귀검사
- `test_glim_gpu_cli.py:35` 미등록 학습 탐지 회귀검사

## 실험 판정 영향

- 처음 131 실행의 step 2600까지 수치는 학습 중 train loss일 뿐이며 성적으로 세지 않는다.
- 634의 실행 조각도 합의 밖·불완주이므로 성적으로 세지 않는다.
- 131은 같은 봉인 시험을 step 0부터 재실행한다.
- 131 비탁월일 때만 3자 합의 후보 132로 넘어간다.
