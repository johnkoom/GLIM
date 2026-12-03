# GLIM4-01C5 Residual Word-Bit Law 사전설계

## C4에서 남은 문제

C4는 네 규모 모두 C3를 0.035~0.055 BPC 이겼지만, WORD/FAR lane은 원래 target을
독립적으로 다시 배웠다. 400k·1M에서 명시 lane 제거 CI가 0을 걸친 것은 근거리와 같은
법칙을 중복 학습한 증거다.

## 등록 학습 순서

1. train 앞 75%로 JOINT·NEAR Boolean base tree를 학습한다.
2. calibration A로 leaf count, B로 base quarter-step weight를 고른 뒤 A+B count를 다시 센다.
3. train 뒤 25%에서 base의 `y-p`와 `p(1-p)`를 계산한다.
4. WORD(4~5)·FAR(6~8)는 target이 아니라 남은 Newton residual만 줄이는 Boolean tree를 배운다.
5. calibration C에서 residual lane quarter-step weight만 고른다. test는 전 과정에서 봉인한다.

입력 상태·경계정렬·grammar·생성기는 C3/C4와 같다. 학습 알고리즘만 독립 target 학습에서
순차 residual law induction으로 바뀌므로 GLIM4-01을 유지한다.

## 게이트

- matched 100k C4 BPC 개선.
- WORD/FAR residual weight 중 하나가 양수.
- residual lane 제거 paired CI95 하한 양수.
- 전체 `char_back>=4` node-conditional shuffle CI95 하한 양수.
- TRUE가 SHUFFLE 우위, 합법·비붕괴 생성.

통과할 때만 동일 모델 25k/400k/1M 곡선을 연다.
