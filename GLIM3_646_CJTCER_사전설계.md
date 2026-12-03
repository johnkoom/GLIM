# GLIM3-646 CJTCER 사전설계

## 발명 질문

645의 독립 `P(C)P(J)P(T)`가 버린 초-중-종 조건의존을 같은 크기의 조건부
삼항 점수로 복원하면, 어휘 8% 이하에서 원본 joint head의 선택을 사실상 보존하는가?

## 알고리즘

동결 GLIM101 hidden을 rank-64 query로 바꾸고, 각 한글 후보의 초성·중성·종성
factor를 순서대로 결합한다. 두 곱항 때문에 중성은 초성에, 종성은 앞의 조합에
의존한다. 이 점수는 shortlist에만 쓰며 최종 순위는 원래 dense joint logits가
그대로 담당한다.

```text
u(C,J)   = tanh(c + j + c*j)
f(C,J,T) = tanh(u + t + u*t)
route(y) = <tanh(W norm(h)), f(C_y,J_y,T_y)> / sqrt(rank)
candidate = topK_hangul(route) union all_nonhangul
final     = original_joint_logits(candidate)
```

## 대조군과 중복 경계

- TRUE와 빈도대 tuple-SHUFFLE은 동일 rank, 동일 파라미터 수, 동일 초기값이다.
- 624처럼 원래 logits에 잔차를 더하지 않으며 BPC 개선을 주장하지 않는다.
- 645의 세 독립 marginal head가 아니라 하나의 ordered joint interaction이다.
- 학습 표적은 실제 다음 token뿐이다. teacher·외부 pretrained model/weight/embedding은 없다.

## 사망 게이트

동결 GLIM101, 동일 분리 train/test cache, `rank=64`, `K=128`에서 모두 만족해야
실제 gather kernel 및 3시드 판으로 승격한다.

```text
gold target recall >= 0.980
원래 dense top1 retention >= 0.995
TRUE target recall - SHUFFLE >= 0.020
candidate fraction <= 0.08
```

하나라도 실패하면 rank·K·epoch 튜닝 없이 646을 닫는다.
