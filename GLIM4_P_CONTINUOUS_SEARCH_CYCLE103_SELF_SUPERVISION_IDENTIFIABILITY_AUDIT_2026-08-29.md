# GLIM4-P 연속탐색 Cycle 103 — 자기복원 신호의 의미 식별가능성 감사

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `SELF_SUPERVISION_NEEDS_A_SEMANTIC_INVARIANCE_PRIOR__NO_NEW_GROUNDING_SIGNAL`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 감사 대상

Cycle102의 미확인 B, 즉 passive next-loss 밖에서 raw sequence가 스스로 제공하는 신호로
`E_p,D_p` 의미추상화를 식별할 수 있는지 본다.

```text
reconstruction / denoising
cycle consistency
contrastive augmentation
internal auxiliary variable
```

## 1. reconstruction과 denoising

`D(E(x))=x`는 정보보존을 강제하지만 latent symbol의 뜻은 고정하지 않는다. 임의의 전단사
`pi`에 대해 다음도 똑같이 복원된다.

```text
E'(x)=pi(E(x))
D'(z)=D(pi^-1(z))
D'(E'(x))=x
```

따라서 exact decoder는 RAPI의 무손실성에는 필요하지만 어떤 latent가 entity/event/relation인지
선택하지 못한다. corruption 복원은 corruption policy가 숨긴 부분의 조건부분포를 배우므로
next/future prediction의 양방향판이지 독립 semantic supervision이 아니다.

## 2. cycle consistency

`F(G(x))=x`도 임의의 전단사 `G`와 역함수 `F`가 만족한다. 실제 CycleGN은 cycle loss만 쓰면
입력=가짜 label=출력인 trivial identity에 일관되게 수렴하고 loss 0을 얻었다. 실제 번역으로
가려면 Transformer MLM pretraining의 언어 prior가 필요했다.

RAPI의 `D_p(E_p(x))=x`만 강화해도 같은 문제가 생긴다. reversible pair의 존재는 의미대응의
정답이 아니다.

## 3. contrastive augmentation

contrastive SSL이 무엇을 같은 것으로 묶는지는 augmentation distribution이 결정한다. 문헌도
augmentation이 representation invariant를 명시한다고 직접 적는다. GLIM의 proper-part mutation을
positive pair로 지정하면 다음 prior를 사람이 넣는 셈이다.

```text
이 초성/중성/종성/bit 변형은 의미를 보존한다.
```

하지만 자연 한국어에서는 이 명제가 일반적으로 거짓이다. 약한 변형만 쓰면 orthographic
identity를 재확인하고, 강한 변형은 단어와 의미를 바꾼다. canonical GLIM 소유의 nonlocal
semantic invariance가 새로 생기지 않는다.

## 4. unsupervised identifiability 경계

Locatello 등은 관측분포만으로 disentangled factor를 식별하는 것이 model/data inductive bias 없이
불가능함을 보였다. 이 정리가 모든 symbolic abstraction의 불가능성을 증명하지는 않는다. 다만
`복원 loss만 있으면 올바른 의미 factor가 저절로 나온다`는 주장은 직접 닫는다.

## 5. 2026 internal auxiliary 양성의 경계

Kim 등은 외부가 아니라 mixing process 안에서 관측되는 source를 conditioner로 써 latent source
subspace를 식별하는 결과를 제시했다. 그러나 조건은 다음과 같다.

- observed source가 이미 구분돼 있음
- volume-preserving mixing과 variability/alignment 조건
- fine factorization에는 known causal graph 사용
- 실제 구현은 distortion을 안정화하는 continuous encoder
- 식별도 subspace permutation과 within-subspace invertible transform까지

GLIM의 초중종 proper-part는 관측 source로 쓸 수 있지만 orthographic source다. 그것이 문장 의미
latent의 알려진 causal parent라는 자연 생성가정은 없다. 따라서 흥미로운 `internal auxiliary`
원리도 현재는 vector/schema/unsupported causal assumption 중 하나다.

## 여섯 메커니즘

| 항목 | 자기복원 계열 | 판정 |
|---|---|---|
| State | discrete code 또는 latent | 정의 가능 |
| Write | encoder가 code 선택 | permutation/trivial ambiguity |
| Compose | encode/decode 또는 view consistency | 의미합성 아님 |
| Read | reconstruction | next semantic query 아님 |
| Credit | reconstruction/cycle/contrastive | invariant prior를 외부 지정 |
| LegalOutput | GLIM-C 가능 | 통과 |
| 비동형성 | 없음 | autoencoder/predictive latent 환원 |
| TRUE ownership | proper-part augmentation뿐 | local surface prior |

## 판정

```text
맞음:
  자기복원은 RAPI encoder/decoder의 건전성 검사로 유용하다.
  internal auxiliary는 외부 label 없이 identifiability를 강화할 수 있다.

틀림:
  reconstruction 또는 cycle consistency가 latent symbol의 의미를 정한다.
  GLIM legal mutation은 자동으로 meaning-preserving augmentation이다.

미확인:
  raw 자연언어 안에 known causal graph 없이 semantic factor를 식별하는 GLIM-owned internal source가 있다.
```

최종 상태는
`SELF_SUPERVISION_NEEDS_A_SEMANTIC_INVARIANCE_PRIOR__NO_NEW_GROUNDING_SIGNAL`.

코드·학습·GPU는 열지 않는다. 다음은 사람이 만든 mutation이 아니라 자연 원문에 실제로 함께
나타나는 정의·인용·반복·다중표현이 paired auxiliary가 될 수 있는지와 그 적용질량을 감사한다.

## 1차 문헌

- Locatello et al., ICML 2019:
  https://proceedings.mlr.press/v97/locatello19a.html
- Dreano et al., CycleGN, WMT 2024:
  https://aclanthology.org/2024.wmt-1.10/
- Saunshi et al., ICML 2022:
  https://proceedings.mlr.press/v162/saunshi22a.html
- Mansfield et al., 2024:
  https://proceedings.mlr.press/v228/mansfield24a.html
- Kim et al., UAI 2026:
  https://proceedings.mlr.press/v337/kim26e.html
