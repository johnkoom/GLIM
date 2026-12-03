# GLIM3-645 CJTPR 사전설계

## 발명 질문

GLIM의 가역 초·중·종 조립을 **확률분해가 아니라 후보 라우팅**에만 쓰면,
기존 joint-token head의 선택을 보존하면서 출력 계산량을 줄일 수 있는가?

## 알고리즘

동결 GLIM101 hidden에서 초성/중성/종성 그룹 확률을 각각 예측한다. 각 음절의
라우팅 점수는 세 log-probability의 합이다. 상위 K개 한글 후보와 모든 비한글을
shortlist로 만들고, 최종 순위와 점수는 기존 joint-token logits가 그대로 담당한다.

```text
route(y|h) = log p(C_y|h) + log p(J_y|h) + log p(T_y|h)
candidate  = topK_y route(y|h) union all_nonhangul
final      = original_joint_logits(candidate)
```

## 중복 경계

- 631처럼 계층 softmax로 확률을 강제 분해하지 않는다.
- 624/633처럼 logits에 구조 잔차를 더하지 않는다.
- dense joint head의 가중치와 순위는 바꾸지 않는다.
- TRUE와 빈도대 matched tuple-SHUFFLE은 동일한 20/22/29 head와 초기값을 쓴다.

## 사망 게이트

동결 GLIM101, 분리 train/test cache. `K=128`에서 모두 만족해야 다음 커널 판으로 간다.

```text
gold target recall >= 0.980
원래 dense top1 retention >= 0.995
TRUE target recall - SHUFFLE >= 0.020
candidate fraction <= 0.08
```

통과 전에는 실제 속도나 BPC 보존을 주장하지 않는다. 외부 pretrained model,
weight, embedding, teacher는 사용하지 않는다.
