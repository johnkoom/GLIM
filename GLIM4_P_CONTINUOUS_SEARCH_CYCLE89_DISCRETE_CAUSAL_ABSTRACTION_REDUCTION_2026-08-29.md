# GLIM4-P 연속탐색 Cycle 89 — 이산 인과추상화의 예측동치 환원

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `OBSERVATIONAL_CAUSAL_STATE_REDUCES_TO_SEALED_PREDICTIVE_QUOTIENT`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM bit를 보존하며 동적 관계를 쓰고 선택 읽기하는 고유 일반 예측기관.

이번 질문:
  next-loss만으로 discrete causal macrostate를 발명하면
  예외장부 없이 address/query와 비국소 관계를 얻을 수 있는가?

직접 관문:
  State/Write/Compose/Read/Credit/LegalOutput,
  기존 predictive quotient와의 비동형성,
  canonical GLIM의 matched SHUFFLE/TOKEN 대비 자연 소유권.
```

## 후보 1 — CSSR causal state

CSSR의 causal state는 과거 `h`들을 같은 전체 미래분포를 갖는 동치류로 묶는다.

```text
h1 ~ h2  <=>  P(Future | h1) = P(Future | h2)
S(h) = [h]~
```

이 정의는 예측충분통계의 최소 재귀 상태라는 장점이 있다. 하지만 raw sequence만 관측하는
GLIM-P에 대입하면 기존 predictive quotient/PDFA/causal automaton과 정확히 같은 객체다.

```text
State:       과거의 미래분포 동치류
Write:       새 관측으로 동치류를 분할하고 successor state를 갱신
Compose:     unifilar transition의 연쇄
Read:        현재 상태의 고정 next-symbol 분포
Credit:      조건부분포 검정 또는 likelihood
LegalOutput: GLIM-C의 합법 다음 branch 위에서 재정규화
```

여섯 칸은 형식상 채워지지만 `Write(address,value)`가 아니다. whole-history class가 바뀔 뿐
주소와 값이 분리되지 않고, `Read`도 외부 query를 받아 임의 관계를 역조회하지 않는다.

저장된 자연실험에서도 TRUE quotient 연결은 local prefix보다 `-0.028605 BPC`, 두 번째 상태는
한 상태보다 `-0.003192 BPC`, test coverage는 `0.3695`였다. 상태 수·미래길이 튜닝은 이미
봉인됐다.

## 후보 2 — observational causal feature learning

관측 자료의 causal-feature partition은 미시 원인 `c`들을 같은 효과분포로 묶는다.

```text
c1 ~E c2  <=>  P(E | do(c1)) = P(E | do(c2))
```

진짜 `do` 자료가 없어서 이를 `P(E|c)`로 대체하고, 자연어 예측에서 `c=history`,
`E=next legal choice`로 두면 CSSR의 row quotient로 되돌아간다. 시간순서는 원인 후보의 방향을
제한하지만 개입동치와 숨은 공통원인 제거를 제공하지 않는다.

효과 기호도 macrostate로 합치면 출력 선택지를 줄일 수 있다. 그러나 서로 다른 합법 출력의
확률차까지 합치면 exact LegalOutput을 잃고, 차이를 residual table로 복원하면 다시 장부다.

matched SHUFFLE/TOKEN은 GLIM 소유권을 재는 귀인 대조군이지, 자연 인과법칙을 식별하는
훈련 개입자료가 아니다.

## 후보 3 — discrete causal representation learning

최근 discrete causal representation learning은 이산 잠재 DAG와 sparse measurement graph의
구조 가정 아래 식별성을 다룬다. 하지만 관측기호-잠재원인의 이분 측정구조와 parametric
probability model이 먼저 필요하며, raw GLIM stream의 next-loss만으로 address/query를
발명하는 연산은 아니다.

causal autoencoder, Markov state abstraction 계열은 neural vector encoder, action 또는
contrastive objective에 의존한다. 이는 무벡터 GLIM 고유 상태 후보가 아니라 generic encoder다.

## 비동형성 검사

| 요구 | causal-state 후보 | 판정 |
|---|---|---|
| raw bit 보존 | 입력 표기는 가능 | 충족하나 generic |
| 동적 `Write(address,value)` | 전체 history class 갱신만 있음 | 실패 |
| 선택 `Read(query,state)` | 고정 next-symbol emission만 있음 | 실패 |
| 관계 합성 | transition 연쇄 | 주소관계 합성이 아님 |
| next-loss Credit | likelihood/검정 | 충족 |
| exact LegalOutput | GLIM-C 결합 시 가능 | compiler 귀속 |
| 기존 상태와 비동형 | predictive quotient와 동일 | 실패 |
| canonical GLIM 자연 소유권 | 새 matched 양성 없음 | 실패 |

문자경계에서 canonical GLIM 부호는 token 문자열의 Hankel matrix 행·열 이름만 바꾼다.
따라서 가역 부호만으로 causal-state 수나 exact predictive-state rank도 줄지 않는다.

## 장부 질문과의 결론

```text
가능:
  큰 GLIM bit장부 + 극소 trainable parameter.
  static retrieval로 이미 알려진 key->value의 key overhead를 줄이는 것.

불가능한 비약:
  parameter가 작으므로 총모델도 작다고 주장.
  causal-state 이름만 붙여 예외장부를 일반화 알고리즘으로 바꾸기.

남은 병목:
  관측 전에 address와 inverse query를 만드는 GLIM-owned 자연 법칙.
```

공정한 비용은 계속 다음처럼 센다.

```text
total deployed bits = learned rule parameters + frozen ledger + dynamic state/delta
```

장부가 커도 Transformer의 dense parameter보다 총 bit·속도·전력이 작을 수는 있다. 이는
실측할 가치가 있는 공학 가설이지만, unseen 관계 일반화와는 별도 주장이다.

## 문헌

- Shalizi, Shalizi, Crutchfield, `An Algorithm for Pattern Discovery in Time Series`, CSSR:
  https://bactra.org/CSSR/
- Chalupka, Perona, Eberhardt, `Visual Causal Feature Learning`, 2017:
  https://www.its.caltech.edu/~fehardt/papers/CEP2017.pdf
- `Discrete Causal Representation Learning`, 2026:
  https://arxiv.org/abs/2603.25017
- `Encoding Causal Macrovariables`, 2021:
  https://arxiv.org/abs/2111.14724
- `Learning Markov State Abstractions for Deep Reinforcement Learning`, 2021:
  https://arxiv.org/abs/2106.04379

## 판정

```text
맞음:
  벡터가 아니어도 장부를 succinct bit structure로 만들어 parameter를 획기적으로 줄일 수 있다.
  장부 포함 총비용까지 이기면 공학적 승리다.

틀림:
  무벡터면 반드시 장부가 커야 한다.
  작은 parameter가 곧 작은 모델 또는 새 일반 예측알고리즘이다.
  observational causal state가 기존 predictive quotient와 다른 RAPI 상태다.

미확인:
  자연 다중환경의 불변성만으로 raw GLIM address/query를 식별할 수 있다.
```

최종 상태는
`BLOCKED_REPEAT__OBSERVATIONAL_CAUSAL_ABSTRACTION_IS_PREDICTIVE_QUOTIENT`.

코드·학습·GPU는 열지 않는다.

## 반복방지 사후관문

자연 다중환경 불변성은 이미 Cycle42에서 감사됐다. 당시에도 feature·target·environment가
주어져야 하고, 불변성은 기존 rule 후보를 거르는 Credit일 뿐 raw GLIM의 State·주소·질의를
만들지 못한다는 결론이었다. 따라서 이 방향은 새 Cycle이나 실험으로 다시 열지 않는다.

다음 탐색은 frontier의 미해결 직접증거인

```text
canonical structured bit code가 matched random/token code보다
비국소 예측회로 또는 표본복잡도를 줄이는 자연자료의 구성적 증거
```

로 이동한다.
