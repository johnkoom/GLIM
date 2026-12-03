# GLIM3-705 GRMC 사전설계

이름: **GLIM Relational Macrocode (GRMC)**.

704까지는 GLIM 구조를 입력, 상태 전이 또는 출력 파라미터의 좌표계에 넣었다. 705는
시간축의 기호 자체를 손실 없이 바꾼다. 연속 한글 구간을

```text
x0, x1, ... -> literal(x0), delta(phi(x0),phi(x1)), ...
```

로 쓰고, 여러 표면 어근에서 반복되는 delta 열을 길이 2~4의 실행 macro로 묶는다.
delta는 초·중·종 모듈러 변환이며 이전 음절에 적용하면 다음 음절이 유일하게 복원된다.
비한글 또는 한글 구간 시작은 literal이라 전체 stream은 exact lossless다.

이는 688/689의 고정 관계 count나 690의 완성단어 전체 프로그램 재사용과 다르다.
부분 관계 프로그램을 **언어모델의 실제 시간 기호**로 만들고, 한 macro가 여러 시작
음절에 실행되게 해 상태 전이 횟수와 학습 사건 수의 규모법칙을 바꾸려는 판이다.

GPU 전 CPU 감사 팔:

- `TOKEN`: 같은 macro 수·최대길이의 표면 음절 macro.
- `TRUE`: canonical GLIM 초·중·종 delta macro.
- `SHUFFLE`: 빈도대 보존 완전이동 GLIM tuple의 delta macro.

각 팔은 train 10M에서만 1,024개 macro를 `(길이-1)*빈도`로 고정하고, untouched 2M을
greedy longest-match로 변환한다. 변환 뒤 동일 order-2 Dirichlet PPM을 평가해 원문
문자당 heldout BPC를 잰다. 후속 신경모델은 모든 팔의 output alphabet을 가장 큰
`V + 19*21*28 + 1024`로 padding해 파라미터·joint 경쟁을 맞춘다.

구현 자격은 다음을 모두 요구한다.

```text
TOKEN_BPC   - TRUE_BPC >= 0.15
SHUFFLE_BPC - TRUE_BPC >= 0.15
TRUE encoded event rate <= 0.90 * min(TOKEN, SHUFFLE)
전 팔 full heldout exact decode
```

실패하면 macro 수·길이·PPM 차수·word boundary를 조정하지 않고 relational macrocode
계열을 닫는다. 통과할 때만 동일예산 causal body를 구현한다. 외부 pretrained model,
weight, embedding, teacher는 사용하지 않는다.
