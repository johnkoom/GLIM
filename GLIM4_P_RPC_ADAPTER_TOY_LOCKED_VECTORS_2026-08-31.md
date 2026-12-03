# GLIM4-P/RPC adapter toy 고정 정답표

날짜: 2026-08-31  
상태: `LOCKED_BEFORE_CODE`

## 목적

word categorical mass와 ESC character branch를 canonical GLIM word-program trie에서 결합할 때
정규화와 경로곱이 보존되는지 코드 전에 정답을 고정한다. 이 문서 작성 뒤 toy 코드의 숫자를 바꾸지 않는다.

## 실제 GLIM 문자 program

고정 cache의 문자표와 `GLIM3_713.true_codewords`로 읽은 값이다. roundtrip failure는 `0`이었다.

| 문자 | program | bits |
|---|---|---:|
| 가 | `10010010110100111100000` | 23 |
| 나 | `10010011100100111100000` | 23 |
| 다 | `1001101011100100111100000` | 25 |
| 라 | `10101010111011100100111100000` | 29 |

word program은 문자 program의 연결이다. 따라서 `가` terminal은 `가다` word program의 정확한 prefix이고,
`나` terminal은 `나다`의 정확한 prefix다.

## 고정 known-word mass

```text
pi(가)   = 0.30
pi(가다) = 0.25
pi(나)   = 0.20
pi(나다) = 0.15
pi(ESC)  = 0.10
```

합은 `1.00`이다.

## 고정 ESC character branch

```text
root:       가 0.40, 나 0.30, 다 0.20, BOUNDARY 0.10
after 가:   BOUNDARY 0.50, 다 0.30, 라 0.20
after 나:   BOUNDARY 0.40, 다 0.60
after 가다: BOUNDARY 0.70, 라 0.30
after 나다: BOUNDARY 0.80, 라 0.20
after 가라: BOUNDARY 1.00
```

각 행의 합은 `1.00`이다.

## 고정 기대값

### root

```text
Z(root)          = 1.00
P(가 | root)     = 0.55 + 0.10*0.40 = 0.59
P(나 | root)     = 0.35 + 0.10*0.30 = 0.38
P(다 | root)     = 0.00 + 0.10*0.20 = 0.02
P(BOUNDARY|root) = 0.00 + 0.10*0.10 = 0.01
합               = 1.00
```

### prefix `가`

```text
K(가) = 0.55
E(가) = 0.40
Z(가) = 0.55 + 0.10*0.40 = 0.59

P(BOUNDARY | 가) = (0.30 + 0.10*0.40*0.50) / 0.59
                  = 32/59
                  = 0.5423728813559322

P(다 | 가)       = (0.25 + 0.10*0.40*0.30) / 0.59
                  = 131/295
                  = 0.4440677966101695

P(라 | 가)       = (0.00 + 0.10*0.40*0.20) / 0.59
                  = 4/295
                  = 0.0135593220338983

합                = 1.00
```

### prefix `나`

```text
K(나) = 0.35
E(나) = 0.30
Z(나) = 0.38

P(BOUNDARY | 나) = (0.20 + 0.10*0.30*0.40) / 0.38
                  = 0.5578947368421053

P(다 | 나)       = (0.15 + 0.10*0.30*0.60) / 0.38
                  = 0.4421052631578947

합                = 1.00
```

### prefix `가다`

```text
K(가다) = 0.25
E(가다) = 0.40*0.30 = 0.12
Z(가다) = 0.262

P(BOUNDARY | 가다) = (0.25 + 0.10*0.12*0.70) / 0.262
                    = 0.9862595419847328

P(라 | 가다)       = (0.00 + 0.10*0.12*0.30) / 0.262
                    = 0.0137404580152672

합                  = 1.00
```

## 경로곱 기대값

```text
P(가, BOUNDARY)
  = 0.59 * (0.32/0.59)
  = 0.32
  = pi(가) + pi(ESC)*0.40*0.50

P(가, 다, BOUNDARY)
  = 0.59 * (0.262/0.59) * (0.2584/0.262)
  = 0.2584
  = pi(가다) + pi(ESC)*0.40*0.30*0.70

P(가, 라, BOUNDARY)
  = 0.59 * (0.008/0.59) * 1.0
  = 0.008
  = pi(ESC)*0.40*0.20
```

`가라`는 known trie에 없는 OOV이므로 ESC branch만 남아야 한다.

## 반드시 실패해야 하는 잘못된 구현

prefix마다 ESC prior `0.10`을 새 latent choice처럼 다시 넣으면 prefix `가`의 잘못된 분모는
`0.55+0.10=0.65`가 된다. 이 구현은 행별 합을 억지로 1로 만들 수 있어도

```text
P_wrong(가, BOUNDARY)
  = 0.59 * (0.30 + 0.10*0.50) / 0.65
  = 0.3176923076923077
  != 0.32
```

라서 direct mixture와 경로곱 동치에 실패해야 한다.

## 고정 gate

```text
actual GLIM program exact match: PASS only
모든 prefix probability sum error <= 1e-12
세 경로의 sequential/direct absolute error <= 1e-12
OOV known-mass contribution == 0
wrong-reset counterexample error >= 1e-6
모든 synthetic raw event가 정확히 한 번 score됨
```

이 gate는 adapter의 확률계약만 판정한다. 자연 BPC, 스케일, GLIM 소유권은 판정하지 않는다.

