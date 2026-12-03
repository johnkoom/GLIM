# GLIM4-01 Selective Far-Bit Router 사전설계

전역 FAR log-odds 합산은 calibration에서 weight 0이 됐다. FAR 단독은 test에서 약
`0.095 BPC`를 개선했지만 FULL과 항상 더하면 중복증거로 악화됐다. 먼 문맥이 없어서가
아니라 언제 켤지 고르지 못한 것이다.

새 판은 FULL/FAR/base 세 확률과 그 차이만 보는 깊이 3의 작은 선택기를 calibration에서
학습한다. 선택기는 원문 bit나 target을 추론 때 보지 않고, 세 예측기의 자신감·불일치로
FAR를 켠다. FAR 입력은 이전과 같은 64개 경계정렬 raw GLIM bit다.

비교는 FAR를 받는 선택기와 base+FULL만 받는 동일 선택기다. 독립 test에서 TRUE gain
`>=0.10 BPC`, FAR 선택기가 no-FAR보다 `>=0.01`, far-bit node순열 CI95 양수,
SHUFFLE/TOKEN margin 각각 `>=0.10`일 때만 정수 Boolean 선택기로 재구현한다.

