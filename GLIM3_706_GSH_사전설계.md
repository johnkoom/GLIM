# GLIM3-706 GSH 사전설계

이름: **GLIM Structural Homotopy (GSH)**.

675는 고정 factor model에서 TRUE가 TOKEN/SHUFFLE를 `0.7409/0.4348 BPC` 이겼지만
dense joint BASE에는 `0.4394 BPC` 졌다. GLIM 공유는 초기 학습에는 유효하지만 끝까지
고정하면 표현 천장이 된다는 직접 모순이다.

706은 모델·추론 그래프를 바꾸지 않고 학습 목적만 coarse에서 exact로 연속 이동한다.
공유 joint token logits `z`에서 각 초·중·종 그룹의 확률질량을 직접 합산한다.

```text
L_exact  = -log softmax(z)[y]
L_group  = mean_r -log sum_{v: role_r(v)=role_r(y)} softmax(z)[v]
L_t      = (1-lambda_t) L_exact + lambda_t norm(L_group)
```

`lambda`는 첫 250/1000 step에서 cosine `1 -> 0`, 이후 정확히 0이다. `norm`은 매 step
loss scalar만 exact CE와 맞추고 gradient 방향은 구조 loss 그대로 둔다. 마지막 750
step과 추론은 모든 팔이 같은 dense joint model·CE다. 추가 parameter나 inference
연산은 없다.

팔은 `TF`, 같은 generic KPS body의 `BASE`, 그리고 `TRUE/TOKEN/SHUFFLE`다. 구조 팔의
차이는 homotopy 동안 target을 묶는 고정 role map뿐이다. 모델 초기값·batch·optimizer,
최종 graph와 파라미터는 같다.

한 시드 등록문:

```text
TF-TRUE >= 0.15
BASE-TRUE >= 0.15
TOKEN-TRUE >= 0.10 and paired CI95 low > 0
SHUFFLE-TRUE >= 0.10 and paired CI95 low > 0
TRUE/BASE wall <= 1.25
```

실패하면 homotopy 길이·곡선·loss scale·role 순서를 조정하지 않고 구조 curriculum
계열을 닫는다. 통과 때만 3시드·4배 데이터로 간다. 외부 pretrained model, weight,
embedding, teacher는 사용하지 않는다.
