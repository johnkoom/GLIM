# GLIM3-692 PPSR 사전설계

`PPSR = Primitive-Program State Recurrence`.

canonical GLIM을 58개 평면 비트나 초·중·종 번호로 읽지 않는다. 자모를 실제 제자
원시명령열 `X/Y/O/UP/DOWN/LEFT/RIGHT`로 복원하고, 각 명령을 학습 가능한 4x4
직교작용자로 만든 뒤 **명령 순서대로 곱한다**.

```text
Q(jamo) = Q(atom_n) ... Q(atom_2) Q(atom_1)
Q(char) = Q(jong) Q(jung) Q(cho)
s_t = decay * Q(char_t) s_(t-1) + write(h_t)
```

작용자는 skew matrix의 Cayley transform이라 노름을 보존하며 서로 교환되지 않는다.
여러 4차원 lane이 병렬로 다른 GLIM 프로그램을 학습한다. GLIM 프로그램은 입력에
더해지는 feature가 아니라 recurrent 상태의 선형부 그 자체다.

기존과의 경계:

- 617: binary Feistel/STE가 아니라 연속 직교작용자와 정상 역전파.
- 621: 음절당 초·중·종 3회전이 아니라 자모 내부 원시명령 전체의 비가환 순서 실행.
- 687: 고정 텐서코드가 저랭크 잔차를 고르는 구조가 아니라 상태전이 행렬의 합성.

팔은 `BASE(identity program) / TRUE / 빈도순8등분 SHUFFLE`. 모든 학습 파라미터,
초기값, 입력 GLIM58, joint softmax, 배치가 같다. 원시작용자는 identity에서 시작해
step0 logits가 정확히 같다.

1시드 관문은 `BASE-TRUE >=0.15`, `SHUFFLE-TRUE >=0.10 BPC`. 실패 시 primitive
program body를 조정하지 않고 종료한다.
