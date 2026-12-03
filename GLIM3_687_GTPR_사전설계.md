# GLIM3-687 GTPR 사전설계

## 발명

`GTPR = GLIM Tensor-Programmed Recurrence`.

GLIM 초·중·종의 합법 Boolean 곱기저를 고정 텐서 코드 `z(x)`로 만든다. 이 코드를
입력 벡터에 더하지 않고, 각 recurrent block 뒤의 저랭크 상태 연산자에 직접 건다.

```text
u_t = down(LN(h_t))
h'_t = h_t + up(u_t * z(x_t)) / sqrt(rank)
```

`up=0` 초기화라 모든 팔의 step0 logits는 완전히 같다. 학습이 진행되면 한 번의
`H->R->H` 계산으로 합법 11,172음절마다 다른 상태 연산자가 생긴다. 프로그램 표와
학습 가능한 어휘별 행은 없고, 모든 학습 파라미터는 음절 사이에 공유된다.

## 기존 축과 경계

- 619처럼 텐서 리프트를 입력에 더하지 않는다. 리프트가 몸체 연산을 조립한다.
- 621의 3차원 회전·단일 스칼라 program strength가 아니다. `R`개 상태 채널을
  독립적으로 선택하는 학습 가능한 저랭크 연산자다.
- 기존 MoE처럼 글자 하나를 전문가 하나에 배차하지 않는다. 초·중·종 곱으로
  연속적인 전체 연산자를 합성한다.
- output residual, 부분키 장부, n-gram, OOV 전용 평가가 아니다.

## 4팔 동일조건

```text
BASE    z=0
TRUE    합법 GLIM 초x중x종 Tensor CountSketch
SHUFFLE TRUE 행을 빈도대 안에서 완전 이동
TOKEN   같은 폭의 고정 고유 random Rademacher 주소
```

모든 팔은 프로그램 모듈까지 같은 trainable parameter 수, 초기값, 배치, optimizer,
joint softmax를 쓴다. 비한글 행은 TRUE/SHUFFLE에서 동일하게 고정한다.

## 1시드 대격차 관문

```text
BASE - TRUE    >= 0.15 BPC
SHUFFLE - TRUE >= 0.10 BPC
TOKEN - TRUE   >= 0.10 BPC
```

세 조건을 모두 넘을 때만 확대·3시드를 연다. 실패하면 텐서-프로그램 몸체를
미세튜닝하지 않고 종료한다.

외부 pretrained model·weight·embedding·teacher는 쓰지 않는다.
