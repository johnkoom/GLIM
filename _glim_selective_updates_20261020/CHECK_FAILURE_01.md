# 준비 검산 실패 보존

첫 check.py 실행은 노화 fixture의 최종 assertion에서 실패했다. fixture가 reward/weight를 직접 넣으면서 해당 증거의 last 시각은 초기값-1로 남겼다. 실제 학습 갱신에서는 reward/weight/last가 함께 갱신된다. 학습기를 바꾸지 않고 fixture의 두 last만0으로 지정했다. 최초 check 원본은 check.before-fixture-age-fix.py에 보존했다. 자연어 학습·평가를 실행한 실패가 아니며 자연어 캠페인 계약은 아직 봉인하지 않았다. 첫 도구 실행 경과2.417662초, CPU/RSS는 별도 계측하지 않았고0으로 세지 않는다.
