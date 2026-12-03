# GLIM4-P 연속탐색 Cycle 161 — 철자 치환의 식별가능성·노출량 대조 감사

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__ATOMIC_CIPHER_IS_LABEL_RENAMING__PREFIX_EXPOSURE_CONTROL_LOCKED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE
```

## 활성 GOAL 카드

- 미해결 병목: canonical GLIM proper-part가 자연 비국소 예측관계의 학습·보존·선택 읽기를
  matched TOKEN/SHUFFLE보다 유한표본·MDL에서 개선한다는 직접증거가 없다.
- 직접 측정값: 같은 원문의 BPC, 적용질량 `>=5%`, TRUE-local `>=0.05 BPC`,
  TRUE-SHUFFLE/TOKEN 각각 `>=0.03 BPC`, total MDL.
- 범위 잠금: 암호 해독, 개인정보 보호, downstream transfer를 GLIM-P 성공으로 바꾸지 않는다.

## 검색 질문

Cycle160이 남긴 질문은 다음이었다.

> 자연 원문의 symbol identity·빈도·위치·경계를 전단사 치환한 연구가 canonical 구조만의
> 유한표본 next-loss 이득을 직접 분리했는가?

결론은 `아니오`다. 찾은 1차 연구는 치환 뒤에도 generic LM이 반복·공기·통사 패턴을 배울 수 있음을
보였지만 canonical GLIM proper-part와 matched random legal factorization을 비교하지 않았다.

## 1차 문헌 판정

### Lexinvariant Language Models, NeurIPS 2023

고정 lexical embedding 없이 sequence마다 새 random Gaussian vector를 부여한 Transformer가 긴 문맥에서
lexical permutation을 문맥 내 복원하고 substitution-cipher key를 높은 정확도로 추론했다.

이는 `symbol 이름 없이도 equality·co-occurrence·order로 역할을 복원할 수 있다`는 양성이다. 그러나
실제 State/Read는 dense Transformer vector이고, 일대일 치환에도 남는 equality pattern은 Cycle73의
TOKEN-invariant 정리와 정확히 같다. canonical GLIM 내부 조립관계의 증거가 아니다.

근거: <https://openreview.net/forum?id=NiQTy0NW1L>

### Crypto-LLM, IJCNLP-AACL 2025

551M Llama 3를 암호문 약 7.5B token으로 pretrain한 뒤 평문 2.5B token으로 continual pretrain했을 때,
평문 2.5B만 학습한 baseline보다 downstream 평균이 `0.348 -> 0.375`, 즉 `7.75%` 높았다. 그러나 두 비교는
총 학습 token/update가 다르고, 암호문과 평문 tokenizer도 따로 학습했다. 논문도 transfer mechanism이
불명확하다고 명시한다.

따라서 이는 암호문 학습의 generic transfer 양성이지, 같은 원문·같은 update·공통 BPC의 structured-code
ownership 증거가 아니다. body도 dense Transformer다.

근거: <https://aclanthology.org/2025.ijcnlp-long.135/>

### cipher decipherment 계열

2018 연구는 neural LM으로 plaintext candidate를 점수화하는 beam search이고, 2023 연구는 recurrence
encoding을 입력받은 causal Transformer가 synthetic/역사 암호를 해독한다. 둘 다 암호 해독 과제와
generic vector body가 의미기관이며 natural LM의 TRUE/SHUFFLE/TOKEN BPC 대조가 아니다.

근거: <https://aclanthology.org/D18-1102/>,
<https://aclanthology.org/2023.findings-eacl.160/>

## 원자 치환 무정보 정리

알파벳 `Sigma`의 전단사 `pi`와, 입력·출력 label 재명명에 닫힌 learner family `A`를 생각한다.
같은 초기 prior와 예산에서 equivariance가

```text
q_{pi(D)}(pi(y) | pi(h)) = q_D(y | h)
```

이면, 원문 `D`와 치환문 `pi(D)`의 common-event negative log likelihood는 항별로 같다.

```text
-log q_{pi(D)}(pi(y_t) | pi(h_t))
  = -log q_D(y_t | h_t)
```

원자 치환은 occurrence site, 빈도, equality, 거리, 순서, 모든 n-gram count를 label만 바꿔 보존한다.
따라서 차이가 나면 `자연 의미가 치환에도 남았다`가 아니라 model의 비대칭 preprocessing,
tokenization, initialization, parameter sharing 또는 optimization bias가 원인일 수 있다.

이 정리는 Cycle56의 fixed-code 상수비용 모사, Cycle73의 equality-only TOKEN 동형,
Cycle110의 true predictive symmetry 필요조건을 결합한 직접 귀결이다. 새 State algebra가 아니다.

## 온라인 GLIM bit learner의 새 노출량 혼입 정리

단순히 같은 codeword multiset을 문자 사이에서 바꾸는 것만으로도 GLIM-P 대조는 충분하지 않다.
문자 `a`의 train occurrence 수를 `n(a)`, compiler path를 `phi(a)`, legal prefix choice state를 `s`라 하자.

```text
V_s(phi) = sum_a n(a) * 1[s is visited on phi(a)]
B_{s,b}(phi) = sum_a n(a) * 1[phi(a) takes branch b at s]
```

`V_s`는 state별 update/sample 수이고 `B_{s,b}`는 branch imbalance다. TRUE와 SHUFFLE에서 이것들이
다르면 관계 기억이 전혀 없는 state별 Bernoulli count learner도 다른 BPC를 낼 수 있다. 따라서
TRUE 우위를 canonical nonlocal relation으로 귀속하려면 unweighted codeword multiset, 문자 빈도,
총 bit 길이만 맞추는 것으로 부족하다.

이 조건은 Cycle147의 HBR FORM type-graph `row/column degree` 대조보다 강하다. HBR은 word-type FORM
evidence의 endpoint margin을 맞췄다. online bit learner는 corpus token frequency가 곱해진 **prefix-state
방문량과 branch exposure**까지 직접 학습량으로 사용하므로 별도 exact match가 필요하다.

## 이후 SHUFFLE에 잠그는 식별가능성 계약

GLIM-P proper-part ownership용 compiler intervention은 최소한 다음을 만족해야 한다.

```text
1. 원문 문자열, occurrence site, train/validation split은 모든 arm에서 동일.
2. character -> leaf mapping은 injective이고 출력은 같은 legal support에 정확 정규화.
3. 문자별 code length, choice-event 수, forced/choice schedule을 exact match.
4. 모든 legal prefix state의 V_s와 모든 branch의 B_{s,b}를 train-only에서 exact match.
5. parameter, optimizer update, character count, common BPC, model/search MDL을 match.
6. 위 margin을 보존한 채 character와 GLIM proper-part의 고차 incidence만 randomize.
7. 바뀐 character type과 corpus token mass가 각각 90% 미만이면 weak intervention으로 중단.
8. nonidentity exact control의 존재성과 생성 편향을 validation 열람 전에 증명.
```

4번을 맞출 수 없는 경우 그 SHUFFLE은 GLIM-C compiler 효율 대조로는 쓸 수 있어도 GLIM-P
동적 relation ownership 대조로는 쓰지 않는다. canonical code가 고빈도 문자에 유리한 짧은 경로를 주는
효과는 별도 GLIM-C 주장으로 분리한다.

## 여섯 메커니즘 감사

| 항목 | 문헌이 실제 제공한 것 | GLIM-P 판정 |
|---|---|---|
| State | Transformer hidden 또는 plaintext LM | generic vector body |
| Write | gradient update | raw GLIM address/value 분리 없음 |
| Compose | self-attention/Transformer | GLIM 합성 불변량 없음 |
| Read | attention 또는 beam-search LM score | canonical bit selective read 아님 |
| Credit | cipher/plaintext task loss | matched common-BPC 귀속 없음 |
| LegalOutput | tokenizer softmax | GLIM legal joint output 아님 |

## 근본·형식·공학 카드

```text
근본 구조:
  atomic symbol 이름이 아니라 character↔GLIM proper-part incidence와 legal prefix execution만
  GLIM 고유 개입 대상이다.

형식 계약:
  가역성·prefix-free legality·mass 1을 유지하고 common character event의 BPC로 비교한다.

공학 경로:
  compiler path가 만드는 forced/choice 절약은 GLIM-C로 별도 측정한다. relation body의 속도·메모리·전력
  우위는 아직 없다.

generic 부분:
  lexical permutation invariance, cipher recovery, Transformer transfer.

GLIM 고유분:
  prefix exposure를 exact matched한 뒤 남는 canonical proper-part의 nonlocal regret 감소만 해당한다.

미확인 주장:
  위 exact control이 90% 이상 token-mass intervention으로 존재하는지, 존재해도 TRUE ownership이
  +0.03 BPC·5% 질량을 넘는지.
```

## 실패사 환원과 다음 비동형 조건

- 원자 substitution cipher: Cycle56/73/110의 label/equality 동형.
- recurrence encoding: Cycle35/46의 nominal/register state 또는 dense Transformer resolver.
- 암호문 pretraining: generic transfer와 별도 tokenizer; GLIM bit causality 없음.
- 단순 codeword permutation: prefix exposure를 안 맞추면 F8 control confound.

따라서 새 CPU 후보는 없다. 다음 이론 감사는 새 알고리즘 이름이 아니라 다음 존재성 문제로 이동한다.

> canonical GLIM legal leaf 집합에서 `V_s`와 `B_{s,b}`를 exact 보존하면서 token mass 90% 이상의
> character↔proper-part 고차 incidence를 바꾸는 nonidentity compiler randomization이 존재하는가?

존재하지 않으면 SHUFFLE 한 개로 모든 혼입을 제거하려 하지 않고, prefix exposure를 nuisance arm으로
분리하는 식별 설계를 세워야 한다. 존재성 또는 식별식이 닫히기 전에는 code·CPU·GPU를 열지 않는다.
