# GLIM3-655 mLSTM-GLIM Interaction Ownership Audit 사전설계

## 근본 질문

mLSTM이 GLIM에서 좋아진 이유가 범용 관계기억 때문인가, 아니면 GLIM 구조잔차를
Transformer보다 특별히 잘 현금화하기 때문인가. 이 귀속이 없으면 GLIM 전용 몸통
발명 방향 자체가 근거가 없다.

## 단일변수 계약

651과 같은 cache, 첫 10M, schedule, eval starts, seed, 입력식과 네 팔을 그대로 쓴다.

```text
e(x) = LN(token_embedding(x) + alpha(freq(x))*W*code(x))
W(step0)=0

BASE    code=0
TRUE    code=GLIM58
TOKEN   code=고정 unique random58 token address
SHUFFLE code=빈도대 보존 GLIM58 row shuffle
```

651의 causal Transformer body만 2층 mLSTM+FFN body로 교체한다. 네 팔은 동일
파라미터·초기값·batch를 쓰고 step0 logits는 exact identity여야 한다. 외부 package
`xlstm==2.0.5`의 코드만 사용하며 pretrained model·weight·embedding·teacher는 없다.

## 사망 게이트

```text
BASE-TRUE    >= +0.030 BPC, paired CI lower > 0
TOKEN-TRUE   >= +0.015 BPC, paired CI lower > 0
SHUFFLE-TRUE >= +0.015 BPC, paired CI lower > 0
```

1배 1시드가 모두 통과할 때만 3시드·4배를 연다. 실패하면 “mLSTM이 GLIM 구조를
특별히 읽는다”는 가설을 기각하고, GLIM 전용 동역학보다 OOV·계산·형태 부스터 축을
우선한다. 이 판 자체는 새 초고성능 알고리즘 승격이 아니라 발명축 귀속 감사다.
