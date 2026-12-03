# GLIM3-665 Cross-Donor Jackknife Trust Bound 사전설계

664는 calibration 평균이 ㅋ cold alpha1을 선택했지만 새 test 글자에서 깨졌다. 665는
calibration occurrence를 바로 합치지 않고 donor 문자별 `alpha0 - global` gain을 먼저
평균한다. 새 글자의 초·중·종 부분키마다 donor gain의 하위 25%를 구하고 세 block을
평균해 conservative trust score를 만든다.

- ledger-train 문자로 donor 장부 작성, ledger-tune 문자 cold exposure 0–3에서 threshold 선택.
- threshold 후보는 사전 고정, TRUE/TOKEN/SHUFFLE 동일 자유도.
- test cold에서 score가 threshold 이상일 때만 648 global alpha, 아니면 alpha0.
- exposure 4+는 663 global body + 팔 공통 exact-ID memory(min4, beta1, mix0.75) 유지.
- test target·외부 model/weight/embedding/teacher 금지.

generic/ㅋ 각각 TRUE gain `+0.50`, TOKEN/SHUFFLE combined 대비 `+0.03` paired CI 양수,
generic 663 대비 악화 `<=0.01`, ㅋ 663 대비 개선 `>=0.02`일 때만 4배·3시드를 연다.

