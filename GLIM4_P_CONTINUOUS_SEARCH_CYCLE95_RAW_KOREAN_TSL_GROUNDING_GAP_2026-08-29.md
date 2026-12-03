# GLIM4-P 연속 이론탐색 95차 — 원시 한국어 TSL projector grounding 공백

작성일: 2026-08-29  
상태: `FORMAL_TIER_SKIP_RETAINED__RAW_KOREAN_PROJECTOR_GROUNDING_UNSUPPORTED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

Cycle93에서 살아남은 tier-skip 상태가 외부 형태소 분석 없이 원시 한글 GLIM 비트열에서
고질량 morphotactic projector를 스스로 만들 수 있는가?

## 문헌에서 실제로 보장한 것

Aksënova·Graf·Moradi(2016)는 다양한 morphotactic dependency가 TSL이며, k를 아는 경우
positive text에서 극한 학습 가능하다고 논증했다. 그러나 논문의 입력표현은 다음을 먼저 정한다.

```text
stem 내부 segment -> x
각 morpheme         -> 하나의 원자 기호
일부 조건           -> stem edge 표지
```

즉 `어느 구간이 stem/affix이고 어느 morpheme type인가`가 이미 입력 alphabet에 들어 있다.
이 정리는 원시 한글 문자열에서 그 projector·경계·형태소 기호를 발명한다는 보장이 아니다.

한국어 형태주석의 직접 사례도 lexicon, suffix transducer, allomorph generator 같은 외부 언어자원을
사용한다. raw next-loss만으로 같은 구조를 얻었다는 증거가 아니다.

## 원시 GLIM으로 내릴 때의 환원

원시 한글 비트 `b_1...b_t`에서 TSL 상태는 projector `pi`가 있어야만 정의된다.

```text
tau_t = suffix_(k-1)(pi(b_1)...pi(b_t))
```

가능한 세 경우는 다음뿐이다.

1. `pi`를 자모 proper-part/음운 feature로 고정한다.
   - GLIM 고유이며 무주석이다.
   - 하지만 현대 한국어 모음조화는 약하고 제한적이라 일반 예측의 고질량 근거가 없다.
2. `pi`를 형태소·접사·stem 역할로 고정한다.
   - morphotactics는 강해질 수 있다.
   - 그러나 형태경계·type lexicon·transducer를 외부에서 공급하므로 GLIM-P의 Write가 아니다.
3. `pi`까지 raw next-loss로 학습한다.
   - substring의 분포문맥으로 type/boundary를 만드는 grammar induction 또는 latent segmentation이다.
   - discrete 후보를 보존하면 parse/rule ledger가 자라고, dense posterior면 vector latent로 돌아간다.
   - 이는 Cycle18/35/74의 봉인 계열이며 새 상태원리가 아니다.

따라서 TSL의 새 원리는 `projector가 주어진 뒤 irrelevant event를 건너뛰는 상태합성`에만 있다.
원시 한국어에서 고질량 projector 자체를 만드는 원리는 아직 없다.

## 여섯 메커니즘

```text
State:       pi가 주어지면 작은 tier suffix로 완성
Write:       raw bit -> morph event projector 생성이 미정
Compose:     projected event 사이에서는 완성
Read:        feature/morpheme transition query는 가능
Credit:      next-loss/MDL은 가능하지만 projector 식별성을 보장하지 않음
LegalOutput: GLIM-C로 가능
```

`Write`가 비어 있으므로 일반 GLIM-P 후보는 아니다.

## 자연자료 관문

현재 확인된 양성은 다음 범위다.

```text
형태론 일반: 이미 형태소 기호화된 TSL 이론
한국어 음운: 약화 중인 제한적 모음조화
한국어 형태: lexicon/transducer/형태주석 의존
full LM:     TRUE/SHUFFLE/TOKEN matched nonlocal BPC 결과 없음
```

그러므로 train-only 자연 적용질량 `>=5%`, local 대비 `>=0.05 BPC`, SHUFFLE/TOKEN 대비
각 `>=0.03 BPC`를 코드 전에 지지할 근거가 없다.

## 근본·형식·공학 판정

```text
근본:
  자모 음운 tier는 GLIM proper-part를 직접 보존한다.

형식:
  tier-skip은 surface distance와 무관한 작은 비벡터 불변량이다.
  다만 의미 있는 projector를 raw stream에서 얻는 식은 없다.

공학:
  projector가 주어지면 작은 rule bank로 싸다.
  projector를 형태 lexicon/parse로 만들면 비용과 관계장부가 앞단으로 이동한다.
```

## 판정

```text
맞음:
  Cycle93의 tier-skip은 이전 고정-lag/장부와 다른 실제 상태 원리다.

틀림:
  morphotactics의 TSL 학습가능성이 raw 한글에서 형태 projector까지 자동 생성한다.

미확인:
  무주석 canonical GLIM projector만으로 고질량 비국소 예측을 소유한다.
```

최종 상태는
`FORMAL_TIER_SKIP_RETAINED__RAW_KOREAN_PROJECTOR_GROUNDING_UNSUPPORTED`.

코드·학습·GPU는 열지 않는다. 다음 탐색은 다중 tier나 k 확장이 아니라, projector를 외부
annotation·dense latent·growing parse ledger 없이 raw canonical GLIM과 next-loss만으로 식별하는
비동형 연산이 실제로 존재하는지에 한정한다.

## 문헌

- Aksënova, Graf, Moradi, `Morphotactics as Tier-Based Strictly Local Dependencies`, 2016:
  https://aclanthology.org/W16-2019/
- Jo, `Korean vowel harmony has weak phonotactic support and has limited productivity`, 2024:
  https://doi.org/10.1017/S0952675724000071
- Berlocher et al., `Morphological annotation of Korean with Directly Maintainable Resources`, 2007:
  https://arxiv.org/abs/0711.3412

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE18_TWO_SIDED_SUBSTITUTION_STATE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE35_REGISTER_OPERATOR_PARSE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE74_MORPHOLOGICAL_ROLE_ADDRESS_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE93_TIER_SKIP_SUBREGULAR_STATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE94_TIER_IDENTITY_TRILEMMA_2026-08-29.md`
