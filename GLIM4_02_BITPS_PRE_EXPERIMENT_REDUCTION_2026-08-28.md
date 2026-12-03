# GLIM4-02 BITPS 사전 환원·여섯 식

작성일: 2026-08-28  
후보: `Branch-Interactive Triangular Predictive State` (`BITPS`)  
판정: `ADMIT_ONE_MECHANISM_GATE__NO_NATURAL_PERFORMANCE_CLAIM`

## 발명문

다음 글자를 한 번에 읽은 뒤 점수화하지 않는다. 합법 GLIM 경로를 한 bit씩 실행하면서,
이미 실행된 **현재 후보 prefix**가 과거 관계상태를 매 분기 다시 질의한다.

같은 문맥상태 `h`에서도 후보 prefix `p0`, `p1`이 다르면

```text
Read(h, p0, C) != Read(h, p1, C)
```

가 될 수 있다. 이것이 부모 계열과 구별되는 인과능력이다.

## 여섯 식

GLIM 선택 사건을 `e=(phase, bit)`라 하고, 현재 prefix의 실행상태를 `r(p)`,
문맥주소를 `h`라 한다. 둘의 결합주소는 `z(p,h)=r(p) tensor h`다. 각 사건에는 공유
학습행렬 `R_e,A_e`와 결합작용자 `K_e=R_e tensor A_e`가 있다.

### 1. State

```text
S = (z, C0, C1, parser)
z,C0,C1 in R^(r*d)
```

`z`는 문맥주소와 현재 후보-prefix를 tensor product로 묶고, `C0,C1`은 관측된 결합주소를
값 bit별로 분리해 남긴다.

### 2. Write

관측된 선택 bit `b` 직전에:

```text
Cb <- lambda Cb + z
C(1-b) <- lambda C(1-b)
z <- K_e z
```

즉 주소는 `h`, 내용주소는 실제 관측 prefix `r(p)`, 값은 `b`다.

### 3. Compose

구간 `X`를 다음 삼각 요약으로 둔다.

```text
z_out = KX z_in
Cb_out = lambda^nX Cb_in + GbX z_in
TX = (nX, KX, G0X, G1X)
```

두 구간은 raw 길이 장부 없이 정확히 합성된다.

```text
nAB  = nA + nB
KAB  = KB KA
GbAB = lambda^nB GbA + GbB KA
```

이는 단순 평균이 아니라 순서가 있는 block-triangular semidirect product다.

### 4. Read

현재 실행 prefix `p`에서:

```text
score_b = Cb^T z(p,h)
P(b | history,p) = softmax(score_0, score_1)
```

후보 prefix를 제거하면 같은 history의 모든 분기가 같은 기억읽기를 받는다.

### 5. Credit

각 선택 bit의 NLL이 `score_0,score_1`에 직접 미분되고, 그 미분은 `r(p)`, 현재 `h`,
그리고 감쇠되어 남은 과거 write에 전달된다. 정답 주소나 별도 role label은 쓰지 않는다.

### 6. LegalOutput

강제 edge는 확률 1, 선택 edge는 위 binary softmax를 쓴다. prefix-free legal trie의 한
leaf까지 조건부 확률을 곱하므로 모든 합법 문자의 공동확률 합은 1이다.

## 기존 계보와의 차이

- `HCPI`: 실제 prefix로 과거 64글자를 휴리스틱 탐색했지만 학습되는 합성상태가 없었다.
- `CPTRM/GBSR`: 관계상태는 있었지만 현재 실제 후보 prefix가 read를 분기시키지 않았고,
  큰 이득은 generic recurrence가 소유했다.
- `GTRS`: 관계합성은 증명했지만 action/query가 정답규칙으로 주어졌고 optimizer step이 0이었다.
- `BITPS`: 관측 branch가 write하고, 다음 실제 branch-prefix가 같은 상태를 선택적으로 읽으며,
  구간 합성식과 next-bit credit가 한 대수 안에 있다.

알려진 선형상태·associative memory 부품을 쓴다. 따라서 세계 최초 부품을 주장하지 않는다.
새 주장 후보는 `후보분기와 관계읽기를 합친 삼각 합성상태` 하나뿐이다.

## 자연 적용 가능성 사전근거

`GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_1M.json`에서 실제 prefix 질의는
TRUE query coverage `0.7900`, base 대비 `0.104135 BPC`, SHUFFLE 최종차 `0.111005 BPC`,
최대 source gap `1442 bit`를 보였다. 다만 TOKEN margin은 `0.059193`으로 기존 승격선을
못 넘었다. 이는 성능 PASS가 아니라, prefix-conditioned read가 희귀 OOV 전용이 아니라는
실험 허가 근거다.

## 단일 mechanism gate

첫 판은 성능 튜닝이 아니다. 아래만 검증한다.

1. 순차 update와 임의 분할 Compose가 일치한다.
2. 같은 `h,C`에서 서로 다른 합법 prefix가 서로 다른 read를 만든다.
3. address/content/prefix/query/RESET 절제가 각각 정답을 무너뜨린다.
4. target에서 source 주소를 역산할 수 없는 latent-layout을 쓴다.
5. optimizer가 실제 next-bit NLL만으로 움직이고 step 0이 아니다.

이 중 하나라도 실패하면 BITPS를 닫고, 폭·감쇠·층·학습률을 바꾸지 않는다.
