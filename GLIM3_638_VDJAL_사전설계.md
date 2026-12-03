# GLIM3-638 VDJAL 사전설계

## 한 줄

봉인 GLIM136의 출력 접시에 token exact 가변깊이 문맥트리와 실제 자모 부분주소
가변깊이 장부를 붙이고, exact가 끊기는 지점에서만 부분주소가 이어지는지 본다.

## 팔

- A: frozen body
- B: token-ID variable-depth context tree
- D: B + true jamo partial-address tree
- E: B + frequency-matched shuffled token-to-jamo tree

## 계약

- 외부 pretrained model/weight/embedding/teacher 없음
- train count만 장부에 기록
- calibration/test target은 build와 route에서 차단
- 동일 heldout 창, step0 identity, finite, probability sum, hash collision 감사
- D가 B와 E를 모두 이겨야 GLIM 소유권

## 사망 순서

1. 10M, 1 split, target-open oracle 포함
2. D-B <= 0 또는 E-D <= 0이면 종료
3. oracle gain < 0.05면 라우터 연구 없이 종료
4. 생존 때만 40M, 3 seeds, 4x 유지율과 paired bootstrap

## 주장 경계

사이드카 preflight다. joint training, 2G 기울기, BPC 1.5 주장은 하지 않는다.
