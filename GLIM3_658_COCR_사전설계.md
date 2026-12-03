# GLIM3-658 Counterfactual OOV Conflict Router 사전설계

657은 occurrence별 alpha 선택 상한이 generic `+0.43978`, ㅋ `+0.49577 BPC`임을
보였다. 658은 target을 보지 않고 648의 global alpha를 쓸지 alpha0(UNK)로 돌아갈지
고른다.

- 648 seed648101의 cache·schedule·positions·code table SHA를 그대로 재현한다.
- calibration 문자를 빈도 교차로 router-train/router-tune에 다시 분리한다.
- 입력 특징은 UNK/raw 두 반사실 실행의 embedding→block→hidden 전달 안정성과
  출력분포 충돌량뿐이다. target·후속 문자·test 통계는 특징에 없다.
- 18개 고정 특징의 선형 logistic router 하나만 쓰며 threshold는 tune 문자에서 고른다.
- TRUE/TOKEN/빈도대 SHUFFLE 각각 같은 특징·학습법·자유도·parameter 수를 쓴다.
- 637의 memory count/lookup router와 달리 메모리 통계 없이 같은 몸의 주소 공개 효과를
  층별로 계측한다.

generic/ㅋ 각각에서 TRUE routed gain over global `+0.05 BPC`, paired CI lower > 0,
그리고 TOKEN/SHUFFLE 대비 소유권 `+0.03`, paired CI lower > 0일 때만 4배·3시드를 연다.
그 전에는 1x seed648101 외 확장 금지다.
