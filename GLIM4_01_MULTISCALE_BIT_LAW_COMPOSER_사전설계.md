# GLIM4-01C4 Multiscale Bit-Law Composer 사전설계

## 문제

C3는 경계정렬로 `char_back>=4`의 인과효과를 증명했지만, 단일 tree 경로는 최대 6개
질문만 쓴다. 강한 1~3글자 법칙이 먼저 분기되면 4~8글자 법칙은 같은 경로에서 경쟁하다
밀려난다. depth나 leaf 문턱을 건드리는 대신 법칙 공간을 분리한다.

## 등록 알고리즘

같은 256 raw-bit tape와 같은 `(char_back, bit_from_end, content/valid)` 주소를 유지한다.

- JOINT: 1~8글자 전체 법칙.
- NEAR: 1~3글자 법칙.
- WORD: 4~5글자 법칙.
- FAR: 6~8글자 법칙.

각 lane은 grammar-node 조건부 Boolean tree와 zero/one 정수 count만 학습한다. 최종 합성은
node prior log-odds에 각 leaf의 node 대비 log-odds 증거를 더한다. lane weight는
`0, 1/4, 1/2, 3/4, 1, 5/4`의 작은 봉인 격자에서 calibration 75/25 split으로 고르고,
선택 뒤 전체 calibration count를 다시 센다. test는 weight 선택과 count 추정에 닿지 않는다.

## 비미세조정·01 유지

depth/leaf/candidate 수는 C3와 동일하다. 바뀌는 것은 단일 법칙에서 독립 다중법칙의
joint-logit 합성으로 가는 학습 구조다. 입력상태·grammar·생성기는 그대로이므로 모델과
알고리즘이 모두 전면 교체된 것이 아니며 GLIM4-01에 남는다.

## 게이트

1. matched 100k C3보다 TRUE char BPC 개선.
2. WORD 또는 FAR weight가 0보다 큼.
3. WORD+FAR 명시 증거를 제거하면 paired CI95 하한이 0보다 큼.
4. `char_back>=4` 전체 feature를 grammar-node 안에서 셔플해도 CI95 하한이 0보다 큼.
5. TRUE가 SHUFFLE 우위, 합법·비붕괴 생성.

한 점 통과 뒤에만 25k/400k/1M 동일 모델 곡선을 연다.
