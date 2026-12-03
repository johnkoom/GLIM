# GLIM4-P/RPC raw-character 생성 의미론

날짜: 2026-08-31  
상태: `FORMAL_CONTRACT__NO_CODE_NO_RUN`

## 1. 발견한 결손

toy의 `BOUNDARY` 한 사건만으로는 자연 raw text likelihood가 닫히지 않는다. 실제 다음 문자는 공백,
쉼표, 따옴표, 마침표 등으로 나뉘며 모두 별도 확률을 가져야 한다. known-word branch의 종료와
GLIM4-01 ESC branch의 실제 구두점 생성을 같은 분포에서 정규화해야 한다.

또한 관계장부의 문장 reset과 어휘상 word 종료는 다르다.

- lexical word 종료: 다음 문자가 비한글이면 항상 종료.
- relation reset: 기존 RFL 계약의 `.!?。！？\n`에서만 reset.
- 공백·쉼표·따옴표 등: raw 문자로는 점수화하지만 relation sequence에서는 transparent separator.

## 2. 상태

```text
mode = OUTSIDE_WORD | INSIDE_WORD
q_state = 모든 실제 문자로 계속 전진하는 GLIM4-01 bitflow state
relation_history = 최근 두 complete surface word terminal 또는 OOV sentinel
pi = word onset에서 한 번 계산해 현재 word가 끝날 때까지 고정한 relation distribution
u = 현재 word의 canonical GLIM program prefix
A(u) = known-word branch의 남은 비정규화 mass
B(u) = ESC branch의 남은 비정규화 mass
```

latent branch가 known이든 ESC든 `q_state`는 실제 관측·생성 문자를 모두 받아 전진한다.

## 3. OUTSIDE_WORD

현재 GLIM4-01 합법 문자분포를 `q(c)`라 하자. 한글 집합을 `H`, 비한글 special 집합을 `N`이라 두면

```text
Q_H = sum[c in H] q(c)
Q_N = sum[c in N] q(c)
Q_H + Q_N = 1
```

최근 두 surface word로 relation expert를 읽어 다음 word-onset 조건부 분포를 만든다.

```text
sum_w pi(w) + pi(ESC) = 1
```

다음 문자가 비한글이면 관계 expert를 열지 않는다.

```text
P(c) = q(c), c in N
```

다음 문자가 한글이면 먼저 GLIM4-01의 총 한글 시작 질량 `Q_H`를 유지한 채, 그 내부 분포만
known-word/ESC relation expert로 재배치한다.

```text
K(c) = sum[pi(w): first_character(w)=c]

P(c) = Q_H*K(c) + pi(ESC)*q(c), c in H
```

전체 한글 질량은

```text
sum[c in H] P(c)
= Q_H*(1-pi(ESC)) + pi(ESC)*Q_H
= Q_H
```

이므로 비한글 질량과 합쳐 정확히 1이다.

한글 `c`가 실제로 나오면 `INSIDE_WORD`로 전환하고 다음을 저장한다.

```text
A(c) = Q_H*K(c)
B(c) = pi(ESC)*q(c)
Z(c) = A(c)+B(c) = P(c)
```

## 4. INSIDE_WORD

현재 surface word prefix를 `u`라 하자. known trie mass는

```text
A(u) = A_terminal(u) + sum[c in H] A(u+c)
```

로 분해된다. 같은 시점의 GLIM4-01 문자분포 `q(c)`에서

```text
Q_N = sum[s in N] q(s) > 0
```

이다. KT smoothing과 probability floor 때문에 `Q_N`은 0이 아니다.

### 다음 문자가 한글

```text
P(c | u) = [A(u+c) + B(u)*q(c)] / Z(u), c in H
B(u+c)   = B(u)*q(c)
```

### 다음 문자가 비한글

known terminal branch는 word 선택에서 이미 종료확률을 소유하므로, 실제 separator의 종류만
GLIM4-01 비한글 조건부분포로 고른다. ESC branch는 원래 문자확률을 그대로 쓴다.

```text
P(s | u)
  = [A_terminal(u) * q(s)/Q_N + B(u)*q(s)] / Z(u), s in N
```

비한글이 나오면 word가 종료되고 `OUTSIDE_WORD`로 돌아간다. 완성 surface가 train vocabulary에 있으면
그 terminal을 relation history에 넣고, 아니면 OOV sentinel을 넣는다. latent known/ESC posterior는
다음 relation identity를 바꾸지 않는다.

## 5. 정규화 증명

INSIDE_WORD에서 모든 다음 문자 분자의 합은

```text
sum[c in H] A(u+c)
+ A_terminal(u) * sum[s in N] q(s)/Q_N
+ B(u) * sum[all legal c] q(c)

= sum[c in H] A(u+c) + A_terminal(u) + B(u)
= A(u)+B(u)
= Z(u)
```

이므로 다음 raw-character 확률 합은 정확히 1이다.

## 6. 점수 보존

- 모든 실제 raw character는 정확히 한 번 점수화한다.
- word onset의 총 한글/비한글 질량은 GLIM4-01과 동일하다.
- relation expert는 한글 word identity 내부의 질량만 재배치한다.
- known word와 같은 철자를 ESC도 생성할 수 있으므로 두 latent path의 확률을 더한다.
- 비한글 separator의 종류는 항상 GLIM4-01 확률로 결정한다.

따라서 relation expert가 나빠도 문자가 누락되거나 공짜 OOV 철자 확률이 생기지 않는다.

## 7. 긴 단어와 OOV

- prefix가 known trie에서 사라지면 `A(u)=0`이고 ESC branch만 남는다.
- 16글자를 넘긴 surface word도 ESC branch로 끝까지 생성한다.
- 완성 surface가 relation vocabulary 밖이면 OOV sentinel이며 다음 Read의 해당 distance expert는 unigram으로 backoff한다.
- 두 칸 전 known word가 남아 있으면 distance-2 expert는 계속 사용할 수 있다.

사건표현에서 `RESET`과 `OOV`는 반드시 분리한다. OOV는 한 lexical slot을 소비하되 run을 끊지 않는다.
따라서 `[KNOWN_A, OOV, KNOWN_B]`는 d1 `A->B`는 만들지 않지만 d2 위치는 보존한다. 기존 RFL의
`None`을 긴 word와 reset에 함께 쓰는 구현은 natural RPC에서 재사용하지 않는다.

## 8. 구현 반례

다음 구현은 모두 실패다.

1. OUTSIDE_WORD에서 relation word mass를 곧바로 1로 두어 공백·구두점 질량을 없앰.
2. known terminal 뒤 실제 separator 종류의 확률을 1로 처리함.
3. `q(s)`를 쓰면서 동시에 `Q_N` 종료확률을 또 곱해 separator 비용을 이중계산함.
4. ESC prior를 매 문자 다시 섞어 latent branch를 reset함.
5. latent branch가 known일 때 q_state에 실제 word 문자를 넣지 않아 이후 GLIM4-01 문맥이 달라짐.
6. 쉼표·따옴표를 raw score에서 누락하거나 relation reset 정책과 lexical boundary를 혼동함.

## 9. GLIM 고유분 경계

이 의미론 자체는 hierarchical word/character mixture라는 generic 확률구조다. GLIM 고유분은 다음뿐이다.

- Cotterell et al. (NAACL 2018)은 모든 문자를 점수화하는 open-vocabulary 평가에서 word/character hybrid
  n-gram과 동일 word를 여러 생성경로로 만들 때의 확률합을 사용한다:
  https://aclanthology.org/N18-2085/
- Matthews et al. (NAACL 2018)은 character sequence, whole word, morpheme의 생성 mixture를 사용한다:
  https://aclanthology.org/N18-1130/
- Roark & Gutkin (SLPAT 2022)은 closed-vocabulary word LM을 open-vocabulary character LM과 섞고 word
  확률을 character-prefix 확률로 제공한다:
  https://aclanthology.org/2022.slpat-1.1/

- q가 token vector가 아니라 canonical executable GLIM bitflow에서 직접 계산됨.
- `u`, known trie와 출력문자가 canonical GLIM program으로 가역 유지됨.
- 모든 한글·special 출력이 GLIM legal language에서 공동 정규화됨.

따라서 adapter 통과를 GLIM 의미 알고리즘 성공으로 세지 않는다. adapter는 RFL 관계정보를 빠짐없는
raw-character LM 시험으로 가져오기 위한 필수 측정·생성 기반이다.

## 10. 현재 판정

```text
맞음:
  word relation mass와 GLIM4-01 raw-character distribution을 확률손실 없이 결합할 수 있다.
  relation reset과 lexical boundary를 분리할 수 있다.

틀림:
  abstract BOUNDARY 하나만 통과하면 자연 raw-text scorer가 완성된다는 주장.

미확인:
  실제 GLIM4-01 q와 RFL pi를 결합했을 때 full BPC가 개선되는가.

다음 코드 gate:
  toy에 H/N 실제 문자 분해, prefix terminal, OOV, separator conditional, q_state 전진을 포함한다.
```
