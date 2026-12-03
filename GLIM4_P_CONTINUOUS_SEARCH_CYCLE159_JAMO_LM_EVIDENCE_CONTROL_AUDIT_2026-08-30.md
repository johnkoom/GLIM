# GLIM4-P 연속탐색 Cycle 159 — 자모 LM 양성의 대조군·소유권 감사

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__JAMO_GAINS_REDUCE_TO_COMPILER_BIAS_OR_PRETRAINED_VECTOR_BODY`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE
```

## 활성 GOAL 카드

- 미해결 병목: GLIM proper-part가 자연 비국소 예측관계를 matched TOKEN/SHUFFLE보다 작게 표현·학습한다는 직접증거가 없다.
- 직접 측정값: 적용질량 `>=5%`, local 대비 `>=0.05 BPC`, TRUE 대 SHUFFLE/TOKEN 각각 `>=0.03 BPC`, total MDL.
- 범위 잠금: 형태분석·번역·NLU의 응용 성능을 일반 GLIM-P 성공으로 바꾸지 않는다.

## 1차 문헌에서 실제 확인된 것

### EACL 2023 — conditional three-hot

한글 음절을 초성·중성·종성의 조건부 공동분포로 출력하면 같은 Transformer 번역 본체에서
syllable/jamo 출력보다 낮은 BPJ를 얻고, embedding/decoder parameter를 최대 `99.6%` 줄여도 번역
품질을 유지했다.

그러나 이 비교는 GLIM TRUE 대 동일 arity·marginal의 무작위 가역 code가 아니다. 이득의 직접 원인은
음절 내부의 알려진 조건부 출력 분해와 parameter sharing이다. 비국소 State/Write/Read의 증거가 아니라
`GLIM-C + LegalOutput` 증거다.

근거: <https://aclanthology.org/2023.eacl-main.172/>

### LoResMT 2025 — jamo BPE

jamo subword는 저자원·작은 vocabulary에서 syllable/byte보다 번역 성능이 좋았지만 high-resource에서는
syllable보다 개선되지 않았다. sequence length, vocabulary allocation, BPE merge, dropout augmentation이
함께 달라져 proper-part predictive law만 분리하지 못한다.

근거: <https://aclanthology.org/2025.loresmt-1.8/>

### ACL Findings 2026 — SCRIPT

형태변형 표지 글자의 `92.75%`가 자모 일부 수정이었고, KoBEST ablation에서 Jamo `73.85`, Stroke
`72.36`, BTS `71.97`이었다. 하지만 SCRIPT는 jamo embedding을 GRU·convolution·pooling으로 dense
subword vector로 만든 뒤 pretrained subword embedding과 cross-attention으로 결합하고 Transformer에
넣는다. 자연 next-symbol perplexity와 matched random legal code를 보고하지 않았다.

이는 사용자의 금지선인 "GLIM 비트가 벡터 전처리 장식으로 소실"되는 구조 자체다.

근거: <https://aclanthology.org/2026.findings-acl.104/>

### EMNLP 2017 — sub-character parser

jamo가 관측공간을 줄이고 dependency parsing을 개선했지만 BiLSTM parser의 supervised downstream
결과다. 자연 autoregressive BPC, 비국소 relation mass, matched code control이 없다.

근거: <https://aclanthology.org/D17-1075/>

## 여섯 메커니즘 감사

| 항목 | 문헌이 실제 제공한 것 | GLIM-P 관문 |
|---|---|---|
| State | Transformer/BiLSTM/PLM dense hidden | generic vector body가 소유 |
| Write | gradient update | raw GLIM address/value 분리 없음 |
| Compose | vector sum, GRU, convolution, attention | 비트 합성 불변량 없음 |
| Read | attention 또는 dense hidden | canonical bit selective read 아님 |
| Credit | 번역·분류·생성 task loss | TRUE/SHUFFLE/TOKEN 귀속 없음 |
| LegalOutput | EACL 2023의 조건부 jamo joint factorization | 유효하지만 GLIM-C 출력 계약에 한정 |

## 전체 실패사 환원

- `형태활용 궤도`: `GLIM_707_713_근본종합` 92~110행에서 같은 SCRIPT 수치와 Jamo/GLIM
  식별력 문제로 이미 기각됐다.
- Cycle 86/90: 자모의 양성은 full-form row 공유와 local morphology parameter sharing으로 환원됐다.
- Cycle 151/153: 저자원 jamo bias는 확인됐지만 nonlocal proper-part regret와 matched ownership은 없다.
- Cycle 156: form code 압축은 predictive behavior exception 압축을 함의하지 않는다.

따라서 형태활용·SCRIPT·three-hot을 새 이름으로 구현하면 `BLOCKED_REPEAT`다.

## 다음에 필요한 비동형 증거

새 CPU 후보를 여는 문헌은 같은 자연 autoregressive corpus에서 아래를 동시에 보고해야 한다.

```text
same body / same sequence sites / same parameter and update budget
TRUE GLIM proper-part vs arity·length·frequency matched random legal factorization vs TOKEN
far residual mass >= 5%
TRUE-local >= 0.05 BPC
TRUE-SHUFFLE >= 0.03 BPC
TRUE-TOKEN >= 0.03 BPC
form law + behavior exceptions + residual + search를 센 total MDL
```

현재 찾은 1차 문헌에는 이 교집합이 없다. 코드·CPU·GPU를 열지 않고, 다음 감사는 자모 표현 논문이
아니라 **자연 비국소 예측에서 구조화 code 대 isomorphic random code의 유한표본 regret를 직접 분리한
연구**로 이동한다.
