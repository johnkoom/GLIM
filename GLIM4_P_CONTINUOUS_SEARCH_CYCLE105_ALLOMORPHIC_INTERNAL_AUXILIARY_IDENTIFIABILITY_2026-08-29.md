# GLIM4-P 연속탐색 Cycle 105 — 받침조건 이형태 내부보조변수의 식별가능성

작성일: 2026-08-29  
대상: `GLIM4-P/AIA-RAPI`  
상태: `NEW_RAW_GROUNDING_INVARIANT_SURVIVES__SCOPE_INTEGRATION_PENDING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

외부 형태소분석기·역할표지 사전·벡터 없이 raw GLIM stream만으로 `은/는`, `이/가`,
`을/를`처럼 표면이 다른 형식을 하나의 잠재 기능기호로 묶을 수 있는가?

Cycle 74의 질문은 "이미 아는 조사를 어느 술어에 붙이는가"였다. 이번 질문은 그보다 앞선
"같은 기능의 두 표면형을 GLIM 비트가 스스로 증명할 수 있는가"다.

## 과거 계보와의 대조

기존 실험은 이 불변량을 학습하지 않았다.

- 116B는 `역사가/철학이`, `뉴스를/조선을`처럼 이미 만들어진 표면 S/O episode에서 exact
  entity address의 256-bit XNOR binding을 평가했다. primary combined accuracy `0.11963`,
  control p95 `0.125`, gap `-0.00537`로 실패했다.
- 119/120은 role scanner가 만든 S/O mention을 첫 오른쪽 술어·topic carry 규칙으로 붙이고
  빈도/방향 purity를 감사했다. 120은 "clause ownership을 직접 표현하거나 독립적으로 정당화된
  event boundary가 필요하다"고 계열을 종료했다.
- 154는 길이 1~3의 exact suffix를 `reversible_exact_glim_suffix_address`로 세는 후보
  장부였다. 판정문도 의미기여·술어결속·완전사건이 아니라고 명시했다.

따라서 `표면 suffix를 이미 역할로 준 뒤 결속`과 `받침 비트로 표면 suffix들의 동일 잠재기능을
원문에서 식별`은 같은 연산이 아니다. 다만 이후 scope 문제가 다시 나타날 수 있으므로 이전
성공으로 판정하지 않는다.

## 관측변수와 잠재변수

공백으로 닫힌 어절의 끝에서 suffix 길이 `1..m`을 모두 후보로 만든다. 공백·문자 경계와
GLIM choice는 원문에 있으므로 형태소 사전은 쓰지 않는다.

```text
C : suffix 직전 음절의 GLIM 종성 존재/종류 proper-part
S : 관측된 surface suffix 후보
Y : suffix 뒤의 raw future-choice 문맥 서명
Z : 아직 이름 없는 잠재 기능기호

S = f(Z,C)
Y ~ P(. | Z)
```

`Y`는 임베딩이 아니다. suffix 자체를 제외한 뒤 동일 문장경계 안에서 관측되는 GLIM-C
choice/boundary의 희소 count 또는 논리조건이다. 사람의 subject/object/topic label은 없다.

## 식별 정리

각 종성조건 `c`에서 `f(.,c)`가 일대일이고 다음이 성립한다고 하자.

```text
1. 같은 Z가 C의 두 조건에서 모두 양의 support를 가진다.
2. Y independent C | Z
3. 서로 다른 Z의 P(Y|Z)는 서로 다르다.
```

그러면 각 surface state `(S=s,C=c)`의 조건부분포는

```text
P(Y | S=f(z,c), C=c) = P(Y | Z=z)
```

이다. 따라서 `C=0` 쪽 surface와 `C=1` 쪽 surface 중 같은 `Y` 분포를 가진 것끼리 대응시키면
`f(z,0),f(z,1)` 쌍과 Z를 **전역 이름 permutation을 제외하고** 복원한다. 사람이 Z를
"주격"이라고 부르지 않아도 다음비트 예측에는 문제가 없다.

실제 언어에서는 독립성이 근사가 되므로 exact equality 대신 다음 두 부분 부호를 최소화한다.

```text
J_pair = DL(pairing, segmentation)
       + sum_z divergence(P_hat(Y|f(z,0)), P_hat(Y|f(z,1)))
       + reconstruction_bits(S | Z,C)
```

잘못된 cross-pair, 예를 들어 기능이 다른 종성형·무종성형을 묶으면 future distribution
divergence가 커진다. suffix를 잘못 자르면 stem reuse와 decoder 부호길이가 커진다.

이 정리는 `reconstruction alone`의 임의 latent permutation 문제를 완전히 없애지는 않는다.
그러나 C가 **raw GLIM 구조에서 관측된 내부 보조변수**이고, C를 고정한 surface 교대와 C를
지운 future invariance를 동시에 요구하므로 Cycle 103의 무제약 autoencoder보다 강하다.

## GLIM 소유권과 TOKEN 반례

GLIM TRUE에서는 C가 모든 한글음절에 같은 위치의 종성 proper-part로 이미 주어진다. 규칙은
문자 종류 수와 무관하게 상수길이다.

TOKEN도 고정 11,172 음절 전체에 대해 `문자 -> 받침종류` lookup을 배우거나 Unicode 조합식을
미리 받으면 같은 계산을 흉내낼 수 있다. 따라서 다음 주장은 금지한다.

```text
금지: TOKEN으로 원리상 계산 불가능하다.
허용: 구조를 주지 않은 matched TOKEN은 같은 quotient를 위해 alphabet-size lookup 또는
      더 많은 표본을 쓰며, 저규모에서 TRUE의 부호길이·미관측음절 일반화 이점이 생길 수 있다.
```

소유권은 오직 다음 control로 판정한다.

```text
TRUE:    실제 종성 bit
SHUFFLE: 음절 사이에서 종성 bit mapping을 train-only permutation
TOKEN:   whole-symbol identity만 제공, 동일 후보수·count budget
```

pairing purity, held-out unseen-stem reconstruction, future NLL, total rule+ledger bytes를 함께
비교한다. TRUE가 TOKEN과 같으면 이론적으로 흥미로워도 GLIM 고유 성공은 아니다.

## 자연질량의 1차 근거

Korean-PUD 통계에서 Case가 있는 token은 `3,187`, 전체의 `19%`다. 이는 외부 통계를 실험
입력으로 쓰는 것이 아니라, 해당 자연 현상이 5%보다 훨씬 작은 희귀현상은 아니라는 사전
근거다. 이 19% 전부가 세 이형태쌍이거나 usable nonlocal proof라는 뜻은 아니다.

- https://universaldependencies.org/treebanks/ko_pud/ko_pud-feat-Case.html
- https://doi.org/10.1075/kl.14.04yl

raw text만으로 형태 paradigm을 완성하는 일반 과제는 여전히 어렵다. SIGMORPHON 2020에서는
제출 7개가 9개 surprise language 평균에서 baseline을 넘지 못했다. 따라서 "형태론 전체가
풀렸다"는 확대도 금지한다.

- https://aclanthology.org/2020.sigmorphon-1.3/

## 여섯 메커니즘의 현재 상태

| 항목 | AIA 단계 |
|---|---|
| State | `(pairing f, latent Z, sparse P(Y|Z), counts)` |
| Write | raw `(C,S,Y)` occurrence를 후보 pair count에 추가 |
| Compose | disjoint count 합과 deterministic re-minimization; 고정 pairing inference는 결합적 |
| Read | `Z,C -> S` inverse decoder와 `Z -> future choice` |
| Credit | prequential NLL + pairing/segmentation MDL + ledger bytes |
| LegalOutput | GLIM-C legal choice만 정규화 |
| 비동형 불변량 | coda intervention을 보존하며 surface가 달라도 같은 future law를 공유하는 quotient |

이 단계만으로 local allomorph prediction과 latent role address는 정의된다. 하지만 동일 Z가 어느
미래 술어/절에 작용하는지는 아직 없다. 즉 Cycle 74/120의 clause ownership 실패를 해결한
것으로 가장하면 안 된다.

## 즉사선과 다음 합성

다음이면 후보를 즉시 폐기한다.

- 미리 `은/는=topic`, `이/가=subject`, `을/를=object`를 공급한다.
- future signature가 vector embedding 또는 형태소분석기 출력이다.
- pairing이 suffix identity table일 뿐 C intervention에 민감하지 않다.
- matched TOKEN이 같은 held-out loss와 부호길이를 낸다.
- 비국소 causal proof가 아니라 suffix 자체 복원 이득만 일반 의미라고 부른다.

살아남는 다음 질문은 하나다.

> Z를 술어에 먼저 hard-attach하지 않고, 문장 안의 모든 미래 legal site에 대한 time-directed
> RAPI certificate 후보로 두어 predictive credit이 유효 scope만 남기면 parser/stack 실패를
> 피하면서 비국소 관계가 되는가?

## 판정

```text
맞음:
  받침 proper-part는 raw text 안에서 이형태 동일성을 식별할 수 있는 내부 보조변수 후보다.
  과거 exact-suffix/role-binding 계열과 다른 식별 불변량이 생겼다.

틀림:
  이 정리만으로 술어결속·절경계·일반 의미가 해결됐다.
  TOKEN이 원리상 이 계산을 할 수 없다.

미확인:
  latent Z가 parser 없이 RAPI의 비국소 causal certificate로 이어지고,
  TRUE가 SHUFFLE/TOKEN을 각각 0.03 BPC 이상 이긴다.
```

현재 상태는
`NEW_RAW_GROUNDING_INVARIANT_SURVIVES__SCOPE_INTEGRATION_PENDING`.

