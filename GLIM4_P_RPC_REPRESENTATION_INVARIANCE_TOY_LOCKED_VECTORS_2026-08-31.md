# GLIM4-P/RPC 표현 불변성 toy 고정 정답표

날짜: 2026-08-31  
상태: `LOCKED_BEFORE_CODE__KNOWN_WORD_OWNERSHIP_CONTROL`

## 1. 고정 word 분포

```text
pi(가)   = 0.30
pi(가다) = 0.25
pi(나)   = 0.20
pi(나다) = 0.15
pi(ESC)  = 0.10

known mass = 0.90
total mass = 1.00
```

이 문서는 known branch의 표현 불변성을 검사한다. ESC의 raw-character mixture는
`GLIM4_P_RPC_RAW_CHARACTER_TOY_LOCKED_VECTORS_2026-08-31.md`가 담당한다.

## 2. `DIRECT_WORD`

기준 확률은 위 `pi` 그대로다.

```text
known NLL for sequence [가, 가다, 나, 나다]
  = -log2(0.30) -log2(0.25) -log2(0.20) -log2(0.15)
  = 8.795859283219775 bits
```

## 3. `TOKEN_LEX_CHAR`

Unicode 문자 trie의 subtree mass:

```text
M(root)=0.90
M(가)=0.55, T(가)=0.30
M(가다)=0.25, T(가다)=0.25
M(나)=0.35, T(나)=0.20
M(나다)=0.15, T(나다)=0.15
```

고정 경로곱:

```text
P(가)   = 0.90*(0.55/0.90)*(0.30/0.55) = 0.30
P(가다) = 0.90*(0.55/0.90)*(0.25/0.55) = 0.25
P(나)   = 0.90*(0.35/0.90)*(0.20/0.35) = 0.20
P(나다) = 0.90*(0.35/0.90)*(0.15/0.35) = 0.15
```

## 4. `ARBITRARY_BINARY`

표면·빈도와 무관하게 다음 길이 2 leaf mapping을 고정한다.

```text
가   -> 00
나다 -> 01
가다 -> 10
나   -> 11
```

subtree mass:

```text
M(root)=0.90
M(0)=0.45, M(00)=0.30, M(01)=0.15
M(1)=0.45, M(10)=0.25, M(11)=0.20
```

고정 경로곱:

```text
P(가)   = 0.90*(0.45/0.90)*(0.30/0.45) = 0.30
P(나다) = 0.90*(0.45/0.90)*(0.15/0.45) = 0.15
P(가다) = 0.90*(0.45/0.90)*(0.25/0.45) = 0.25
P(나)   = 0.90*(0.45/0.90)*(0.20/0.45) = 0.20
```

## 5. `JAMO_CJT`

표준 한글 성분경로를 다음처럼 고정한다. `Ø`는 종성 없음이며 한 음절의 합법 terminal 성분이다.

```text
가   -> [ㄱ,ㅏ,Ø]
가다 -> [ㄱ,ㅏ,Ø,ㄷ,ㅏ,Ø]
나   -> [ㄴ,ㅏ,Ø]
나다 -> [ㄴ,ㅏ,Ø,ㄷ,ㅏ,Ø]
```

경로가 길어져도 subtree ratio가 telescope하므로 각 leaf 경로곱은 각각
`0.30, 0.25, 0.20, 0.15`여야 한다.

## 6. `TRUE_GLIM`

실제 canonical program을 고정한다.

```text
가 = 10010010110100111100000
나 = 10010011100100111100000
다 = 1001101011100100111100000

가다 = program(가) ++ program(다)
나다 = program(나) ++ program(다)
```

GLIM bit trie의 모든 branch ratio와 terminal ratio를 곱한 leaf 확률도 각각
`0.30, 0.25, 0.20, 0.15`여야 한다.

## 7. 고정 gate

```text
각 arm의 leaf set exact equality
각 arm root known mass == 0.90
각 arm subtree conservation max error <= 1e-12
각 arm leaf path-product 대 DIRECT_WORD max error <= 1e-12
각 arm known NLL 대 8.795859283219775 abs error <= 1e-12
TRUE actual GLIM program exact match
```

반드시 실패해야 하는 구현:

1. terminal mass를 child mass에 포함하지 않아 `가`, `나`를 잃음.
2. root에서 known mass `0.90`을 생략하고 known distribution을 전체확률처럼 사용함.
3. code length로 leaf 확률을 한 번 더 나눠 긴 word를 이중벌점함.
4. arm마다 다른 `pi` 또는 다른 word vocabulary를 사용함.

이 gate가 통과해도 GLIM 품질 우위는 아니다. 오히려 known-word 품질이 arm 사이에서 같아야 올바른 구현이다.
