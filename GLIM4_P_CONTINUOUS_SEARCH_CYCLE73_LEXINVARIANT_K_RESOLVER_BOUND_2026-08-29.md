# GLIM4-P 연속 이론탐색 73차 — lexinvariant K-resolver 경계

작성일: 2026-08-29  
상태: `LEXINVARIANT_EQUALITY_IS_TOKEN_INVARIANT__K_ONLY_BOUNDS_READ_COST`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_73
```

## 활성 GOAL과 이번 병목

```text
활성 GOAL:
  raw GLIM 비트를 보존하면서 동적 의미·문맥 관계를 선택 읽는 GLIM 고유 일반 예측기관.

현재 병목:
  exact route가 만든 K개 occurrence 중 현재 관계에 맞는 것을 고르는 비벡터 resolver.

이번 직접 질문:
  lexical identity를 버리고 반복·동일성 구조만으로 의미를 복원하면
  vector 없이 resolver를 만들 수 있는가?
```

## 새 문헌 증거

`Lexinvariant Language Models`는 고정 token embedding 없이도 lexical permutation에 불변인
LM을 정의했다. 논문의 associated lexinvariant model은 원래 LM `p`에 대해 모든 vocabulary
permutation을 평균한

```text
p'(x_1:n) = E_pi[p(pi^-1(x_1:n))]
```

이며, 문맥이 길어지면 원래 LM의 예측에 수렴하는 보편적 bound를 제시한다. 실험에서는
150M Transformer가 sequence마다 새 random Gaussian embedding을 쓰며, 문자 vocabulary에서
context 511일 때 PPL `3.38` 대 standard LM `2.00`, substitution-cipher key probe는 마지막
구간에서 평균 `99.6%`를 보고했다.

이는 다음을 지지한다.

- 안정된 lexical embedding이 없어도 반복·공기·순서 구조로 문맥 내 역할을 복원할 수 있다.
- 의미 복원의 한 원리는 고정 의미좌표가 아니라 latent permutation에 대한 증거 누적일 수 있다.

그러나 실제 구현의 resolver는 Transformer hidden vector이고, 정리의 `p'`도 강한 원래 LM
`p`를 전제로 한 mixture이지 독립적인 비벡터 학습기관이 아니다.

근거: https://arxiv.org/abs/2305.16349

## 종이 후보: symbolic lexinvariant resolver

```text
State:
  현재 문맥의 first-occurrence/equality pattern과 가능한 lexical permutation들의 posterior.

Write(address,value):
  새 raw GLIM codeword가 나오면 새 symbol class를 만들고 occurrence 순서를 보존한다.

Compose(S_A,S_B):
  A와 B의 partition을 실제 identity correspondence로 병합한다.

Read(query,state):
  K개 candidate context 중 현재 equality pattern과 양립하는 permutation의 질량으로 successor를 고른다.

Credit:
  다음 GLIM branch log-loss로 permutation hypothesis의 Hedge weight를 곱셈 갱신한다.

LegalOutput:
  posterior predictive mass를 GLIM-C legal branch tree에 합산해 질량 1을 보장한다.
```

## equality-only TOKEN 동형 정리

`E(x_1:n)`을 symbol 이름을 지우고 다음만 남기는 표현이라 하자.

```text
- 최초출현 순서
- 같은 symbol의 재출현 위치
- 거리와 순서
```

모든 일대일 lexical permutation `pi`에 대해

```text
E(x_1:n) = E(pi(x_1), ..., pi(x_n)).
```

따라서 route, resolver, credit가 `E`에만 의존하면 TRUE codeword와 일대일 TOKEN codeword를
출력 재명명 외에는 구별할 수 없다. 같은 context와 같은 capacity에서 이 구조는 matched
`TRUE > TOKEN` 고유 마진을 만들 수 없다.

이 결론은 `Lexinvariant LM`의 강점과 정확히 같은 불변성에서 나온다. lexical permutation을
견디는 능력은 실제지만, 그 능력만으로 canonical GLIM 소유권을 주장할 수는 없다.

## exact posterior의 비용 환원

vocabulary 크기가 `d`이면 가능한 permutation은 최악 `d!`개다.

- 전 posterior를 보존하면 factorial mixture ledger 또는 probability vector다.
- 상위 K hypothesis만 남기면 particle/filter state이며 올바른 mapping 탈락을 막을 보장이 없다.
- first-occurrence partition만 남기면 nominal/register/parameterized-string 상태다.
- 원래 LM `p`로 hypothesis를 점수화하면 의미기관은 `p`가 소유한다.

즉 문헌 정리는 벡터 없는 free resolver를 제공하지 않는다. 비벡터 exact inference는 가설 장부로,
실용 근사는 vector Transformer 또는 bounded particle state로 돌아간다.

## 기존 실패 계보 환원

| 이번 구성 | 가장 가까운 과거 계열 | 같은 실패 원인 |
|---|---|---|
| equality/first occurrence | cycle35·46 nominal/register | TOKEN permutation 불변, binder 없음 |
| 미래분포로 class 병합 | GLIM3-618·GLIM4 predictive quotient | local보다 악화, state coverage 부족 |
| K hypothesis posterior | slot/cache/particle ledger | K 밖 mapping 복구 불가 |
| GLIM 부분주소 equality | fragment graph·morphological echo cache | 비국소 ownership이 너무 작음 |

직접 수치도 이 환원을 지지한다.

```text
GLIM4 predictive quotient:
  quotient connection gain over local = -0.028605 BPC

100K fragment graph TRUE ownership:
  vs SHUFFLE = +0.009771 BPC
  vs TOKEN   = +0.012238 BPC

10M causal morphological echo cache:
  canonical fallback over exact = +0.004320 BPC
  gain ownership vs SHUFFLE/TOKEN = +0.005760 / +0.003894 BPC

far raw-bit causal effect:
  +0.003492 BPC, CI [-0.000079, +0.007063]
```

equality pattern에 GLIM 내부 부분비트를 붙이는 수리도 이미 관측된 비국소 고유질량이 없다.

## K-bounded resolver 보존 정리

`Route(q,L)`가 ledger `L`에서 최대 K개 record를 내고 `Resolver(q,C)`가 그 안에서만 고른다고 하자.

```text
correct record not in Route(q,L)
  => Resolver(q, Route(q,L)) cannot recover it.
```

K 제한은 read 비용을 `O(|L|)`에서 `O(K)`로 줄일 수 있지만, route가 보존하지 않은 관계정보를
새로 만들지는 않는다. PCAF가 이 경계를 넘은 이유는 semantic hidden query가 route와 후보
판별을 함께 학습했기 때문이다. K 자체는 semantic mechanism이 아니다.

## 근본·형식·공학 카드

```text
근본 구조:
  raw GLIM codeword identity와 legal execution은 그대로 운반할 수 있다.

형식 계약:
  equality partition과 출력 정규화는 정확하다. 독립 Compose에는 경계 identity map이 필요하다.

공학 경로:
  K-bounded read는 싸다. exact permutation posterior는 factorial이라 싸지 않다.

generic 부분:
  lexical permutation, equality pattern, Hedge, particle filtering.

GLIM 고유분:
  내부 partial-code relation만 가능하지만 기존 비국소 자연 신호가 문턱 아래다.

미확인 주장:
  canonical GLIM 부분구조가 equality 이상의 비국소 role law를 제공한다는 것.
```

## 판정과 다음 검색조건

```text
맞음:
  고정 lexical embedding 없이도 긴 문맥 구조에서 symbol 역할을 복원할 수 있다.

틀림:
  equality/repetition만으로 matched TOKEN과 다른 GLIM 고유 resolver가 된다는 것.

판정:
  NO_NEW_HYPOTHESIS_IN_CYCLE_73
```

새 후보는 equality pattern을 재명명하면 안 된다. 다음에는 다음 둘을 동시에 보여야 한다.

1. GLIM 내부 choice bit가 단순 형태유사도가 아니라 비국소 candidate 포함률을 높이는 자연 증거.
2. 그 candidate 안에서 exact identity·vector·proof path 없이 successor를 고르는 계산 가능한 predicate.

코드·학습·GPU는 열지 않는다. 이론탐색은 계속한다.

## 내부 근거

- `GLIM3_618_예측동치오토마톤_결과.md`
- `GLIM4_01_PREDICTIVE_QUOTIENT_BIT_AUTOMATON_1M.json`
- `GLIM4_01_FRAGMENT_COOCCURRENCE_GRAPH_100K.json`
- `GLIM4_01_CAUSAL_MORPHOLOGICAL_ECHO_CACHE_10M.json`
- `GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_1M.json`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE35_REGISTER_OPERATOR_PARSE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE46_NOMINAL_BINDING_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE72_PCAF_SUCCESS_CAUSE_REDUCTION_2026-08-29.md`
