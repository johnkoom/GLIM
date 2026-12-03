# GLIM4-02 post-GRBE gate correction and PCBR algebra

작성일: 2026-08-27  
판정: `THEORY_PASS__AUTHORIZE_EXACTLY_ONE_SYNTHETIC_CAUSAL_GATE`

## 1. 이전 비환원 조건의 오류

이전 gate는 동시에 다음을 요구했다.

1. 임의 주소 `r`와 값 `v`의 pair-swap을 분리한다.
2. `Read(r, S)=v`로 값을 복원한다.
3. associative memory, key-value state, pointer/table로 환원되지 않는다.

1과 2를 만족하는 `(Update, Read)`는 정의상 유한 부분함수 `r -> v`를 구현한다. 같은
함수는 행 목록, 희소행렬, trie, register bank 중 하나로 항상 부호화할 수 있다. 따라서
3을 추상 기능 수준에서 요구하면 가능한 후보를 전부 금지한다. 이 조건은 틀렸다.

수정한 비중복 문은 다음이다.

```text
같은 추상 관계기억이라는 이유로 죽이지 않는다.
대신 기존 구현의 변수명만 바꾼 같은 update/read 식, 같은 충돌 방식,
같은 시간·메모리 복잡도이면 죽인다.
```

새 발명 후보가 증명해야 할 것은 관계기억이 아니라 다음 세부 결합이다.

- GLIM 실행 phase/bit가 주소를 만드는 실제 연산선이다.
- 값은 anonymous sum에 섞이지 않고 분리된 live cell에 보존된다.
- 한국어 후치구조처럼 값이 먼저 오고 주소 단서가 뒤에 와도 causal commit이 된다.
- 읽기는 전체 과거를 유사도 검색하지 않고 컴파일된 주소로 직접 간다.
- 출력은 합법 GLIM 음절의 공동확률이다.

## 2. 후보: PCBR

이름: `Postfix-Compiled Binding Register`  
핵심: 내용을 먼저 임시 보관하고, 뒤따르는 GLIM 후치 비트가 그 내용을 어느 live cell에
넣을지 컴파일한다.

각 완성 글자 `w`의 입력은 ID가 아니라 실행사건 집합이다.

```text
X(w) = {(phase q, observed bit b)}
```

현재 어절의 원문 GLIM component path를 임시 buffer `B`에 순서대로 붙인다. learned
Boolean controller는 뒤에 도착한 후치 경로 `s`를 읽어 주소비트와 동작비트를 낸다.

```text
a(s)_j = OR_c [ ((X(s) & must1_jc) == must1_jc)
                 AND ((X(s) & must0_jc) == 0) ]
mode(s) in {CONTINUE, COMMIT, QUERY, CLEAR}
```

`a`는 역할 이름을 미리 받은 one-hot label이 아니다. raw phase-bit clause가 next-GLIM
joint loss를 줄이는 방향으로 train에서 선택한 latent binary address다.

`COMMIT`이면 분리 register에 쓴다.

```text
M[a] <- B
B <- empty
```

`QUERY`이면 같은 compiler가 만든 주소를 직접 읽는다.

```text
R <- M[a]
```

주소가 `p` bit면 dense similarity scan 없이 radix traversal `p`회로 cell을 찾는다. 봉인
합성판은 작은 고정 bank로 구현하되, 의미상 상태는 `address -> raw GLIM path`인 live
register다. corpus 횟수나 문맥표는 저장하지 않는다.

출력은 `R`의 초·중·종 path와 현재 grammar state를 사용해 합법 음절 `y` 전체에 대해
하나의 energy를 만들고 한 번만 정규화한다.

```text
P(y | state) = softmax_y(E_local(y) + E_register(y, R)), y in legal GLIM syllables
```

독립 초/중/종 BCE 뒤 조합은 금지한다.

## 3. 결속 불변량

서로 다른 주소 `r1,r2`, 값 `u!=v`이고 주소 충돌이 없을 때:

```text
M1 = Commit(r1,u, Commit(r2,v, empty))
M2 = Commit(r1,v, Commit(r2,u, empty))
M1 != M2
Read(r1,M1)=u, Read(r2,M1)=v
Read(r1,M1 + cells at addresses other than r1)=u
Commit(r1,u) and Commit(r2,v) commute
```

관계용량은 cell 수 `K`와 값 path 상한 `C`에 따라 `K*C` bit로 명시적으로 증가한다.
무한 문맥을 고정폭으로 정확히 기억한다는 주장은 하지 않는다.

## 4. 기존 계열과의 정확한 차이

- `PLSB/GRBE`: 여러 source가 anonymous recurrent vector 하나에 합쳐졌다. PCBR은
  address-content pair를 cell 경계로 보존한다.
- `mLSTM/fast weight`: `key outer-product value`를 한 행렬에 중첩하지 않는다. 주소별
  cell이 분리되어 superposition crosstalk가 없고 direct radix read를 쓴다.
- `Transformer/binary resonance`: 과거 row 전부와 query similarity를 계산하지 않는다.
  compile된 주소 하나를 읽으므로 read cost가 sequence length와 무관하다.
- `GLIM3-155`: gold SRL role과 corpus success ledger를 쓰지 않는다. PCBR controller는
  raw next-bit/joint loss만 받고, memory는 한 현재 sequence 안에서만 산다.
- `Structural Episode Pointer`: 과거 원문 위치를 찾아 따라가지 않는다. 후치 clause가
  live value를 주소 cell에 commit한다.
- `fixed role slot`: subject/object 같은 역할명을 배선하지 않는다. slot 의미는 clause
  학습으로 정해지고 slot permutation은 동일한 모델이다.

관계기억이라는 추상 범주는 기존이다. 후보 신규성은 `후치 causal commit + GLIM
phase-clause address compiler + direct binary register + exact joint decoder`의 계산계약이다.

## 5. 정확히 한 번 허용하는 합성 인과검증

시험지는 기존 GRBE의 marker-before-source를 쓰지 않는다. 자연 한국어 순서에 맞춰
`content -> postfix`로 둔다.

- 서로 다른 두 주소의 content-postfix block과 네 decoy block을 매 표본 섞는다.
- target query는 둘 중 하나의 주소를 요구한다.
- train/test의 content 조합, block 순서, postfix 표면 조합을 모두 분리한다.
- postfix 주소는 한 개 완전문자 ID가 아니라 여러 canonical GLIM component가 공유하는
  phase-bit 규칙으로만 일반화할 수 있게 만든다.
- TRUE/빈도·길이 일치 SHUFFLE/TOKEN은 같은 cell 수, clause 수, update/read 수를 쓴다.
- 주소 의미, 정답 lane, source 위치를 코드에 쓰지 않는다.
- controller clause와 joint readout만 train next-symbol loss에서 배운다.

필수 절제:

- `PAIR_SWAP`: 두 content만 교환하면 두 query 답도 교환돼야 한다.
- `POSTFIX_SWAP`: postfix만 교환하면 선택 결과가 교환돼야 한다.
- `ZERO_POSTFIX`: 주소선 제거 시 성능이 붕괴해야 한다.
- `DECOY_INJECT`: 무관 cell을 늘려도 읽은 값이 변하지 않아야 한다.
- `ANONYMOUS_SUM`: 같은 용량의 합산상태보다 좋아야 한다.

봉인 문:

- TRUE held-out full-syllable exact accuracy `>=90%`.
- TRUE target BPC가 SHUFFLE/TOKEN/ANONYMOUS_SUM보다 각각 `>=1.00` 낮다.
- PAIR_SWAP/POSTFIX_SWAP causal exactness `>=95%`.
- ZERO_POSTFIX 악화 `>=2.00 BPC`.
- DECOY_INJECT prediction mismatch `0`.
- pair-swap state collision `0`, target leakage `0`, joint mass error `<=1e-9`.
- 하이퍼파라미터 재탐색과 두 번째 합성판은 금지한다.

## 6. 주장 경계

통과해도 자연어 의미, RWKV/Transformer 우위, 세계 최초를 뜻하지 않는다. 통과 의미는
`GLIM 후치 비트가 anonymous state 없이 live address-content binding을 학습·실행할 수
있다` 하나뿐이다. 통과 뒤 전체 실패사를 다시 감사하고, 실제 말뭉치의 후치 적용질량과
train-only 하한이 없으면 자연 GPU 학습을 열지 않는다.

## 근거

- `GLIM4_02_POST_GRBE_BINDING_INJECTIVITY_GATE_2026-08-27.md`
- `GLIM4_02_THREE_BLOCK_BASE_HYPOTHESIS_REAUDIT_2026-08-27.md`
- `GLIM4_02_GRBE_EXACT_CREDIT_CEILING_RESULT_2026-08-27.json`
- `GLIM4_01_BOOLEAN_RELATION_ATTENTION_KERNEL_1M.json`
- `GLIM4_01_STRUCTURAL_EPISODE_POINTER_10M.json`
- `glim3_155_finite_eligibility_trace_binder_results.json`
