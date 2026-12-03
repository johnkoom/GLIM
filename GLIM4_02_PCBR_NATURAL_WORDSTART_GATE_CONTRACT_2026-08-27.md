# GLIM4-02 PCBR 자연 word-start 봉인 계약

작성일: 2026-08-27  
상태: `ONE_NATURAL_EXPERIMENT_ONLY`

## 질문

합성에서 검증한 PCBR의 분리 register가 자연 한국어에서도 word-final GLIM 후치경로를
latent 주소로 배워, 같은 크기의 최근문맥/FIFO와 SHUFFLE/TOKEN보다 다음 어절 첫 음절을
더 잘 예측하는가?

## 고정 입력과 상태

- corpus: `glim_61_corpus_cache_50m.npz`.
- train 첫 `1,000,000` 문자, validation 첫 `100,000`, test 다음 `200,000`.
- 공백·구두점으로 한글 어절을 나누고 `.?!\n`에서 register를 reset한다.
- 문장이 32어절을 넘으면 32어절 단위로 reset한다. 모든 arm에서 동일하다.
- 현재 어절 전체의 마지막 4음절 GLIM58은 local feature다.
- 마지막 음절은 postfix address source다.
- 마지막 음절을 뺀 content의 마지막 4음절 GLIM58을 4개 live cell 중 하나에 쓴다.
- 한 음절 어절은 content가 없으므로 write하지 않는다.

주소 controller는 postfix의 초성 payload 16bit와 중성 payload 10bit, 총 26bit를 읽는
hard 4-way threshold circuit이다. forward는 argmax one-hot이고 backward만 softmax
straight-through를 쓴다. 역할명·particle 목록·형태소 분석·gold SRL은 없다.

```text
a_t = hard_onehot(W_addr * postfix_bits + b)
M_t[j] = content_t if a_t[j]=1 and content exists else M_(t-1)[j]
```

예측 feature는 `local232 + four_cells928 + occupancy4 = 1164bit`다. 59개 합법 GLIM
choice state마다 linear residual 하나를 내며, 고정 grammar bias와 더한다. 다음 첫 음절의
실제 GLIM path를 따라 BCE를 합산한다. 각 node의 0/1 조건부 확률이므로 합법 11,185개
codeword 전체에서 정확히 정규화된다.

## 동조건 arm

모든 arm은 같은 data order, 초기 state, 1164x59 readout, optimizer, epoch를 쓴다.

- `TRUE_PCBR`: canonical GLIM, learned hard address.
- `TRUE_LOCAL`: 같은 parameter/state 폭이지만 memory read를 0으로 막음.
- `TRUE_FIFO`: 같은 4x232 state에 최근 content 네 개를 순서대로 저장.
- `SHUFFLE_PCBR`, `SHUFFLE_LOCAL`: exact choice-length derangement.
- `TOKEN_PCBR`, `TOKEN_LOCAL`: Hangul codeword 전역 전단사.

controller 108개 parameter는 LOCAL/FIFO에서 결과에 연결되지 않지만 state dict와 총
parameter 수는 동일하게 유지한다. 외부 model/weight/embedding/teacher는 없다.

## 고정 학습

- seed `4020828`, batch 128 sentence chunks, epoch 12.
- AdamW, LR `0.003`, weight decay `1e-4`, clip `1.0`.
- validation BPC 최저 epoch 하나를 선택하고 test는 한 번만 연다.
- width, LR, epoch, address 수, word span을 결과 뒤 바꾸지 않는다.
- 두 GPU가 모두 유휴면 arm을 둘씩 병렬 실행한다.

## 측정

모델은 word-start target만 점수화한다. 전체문자 환산 이득은 다음과 같다.

```text
overall_gain = (LOCAL_target_BPC - PCBR_target_BPC)
               * test_word_start_targets / test_characters
```

TRUE ownership은 각 arm의 local 대비 이득 차이로 계산한다. code 자체의 절대 BPC 차이를
ownership으로 세지 않는다.

TRUE checkpoint에는 재학습 없는 절제를 건다.

- `ZERO_MEMORY`: readout의 네 cell과 occupancy만 0.
- `RESET_EACH_WORD`: 매 write 전 register reset.
- `POSTFIX_PERMUTE`: content는 그대로 두고 postfix 주소입력만 고정 permutation.
- `CONTENT_PERMUTE`: postfix는 그대로 두고 content만 고정 permutation.

## 선행 정확성 문

- legal words `11,185`, choice states `59`, GLIM58 injective.
- train/cal/test 원문 slice disjoint.
- 세 encoding arm의 sentence/target 수, target semantic characters 동일.
- SHUFFLE choice length mismatch 0, 두 control bijection.
- PCBR/FIFO/LOCAL parameter 수와 step-0 tensor hash 동일.
- target GLIM path가 input feature에 들어가기 전 누출 0.
- strict reload test BPC 오차 `<=1e-9`.
- sampled legal mass error `<=1e-6`, 모든 값 finite.

## 승격 문

전부 만족해야 자연 PCBR을 살린다.

- `TRUE_LOCAL - TRUE_PCBR` 전체문자 환산 `>=0.10 BPC`.
- `TRUE_FIFO - TRUE_PCBR` 전체문자 환산 `>=0.05 BPC`.
- TRUE의 local 대비 이득이 SHUFFLE/TOKEN의 local 대비 이득보다 각각 `>=0.05 BPC`.
- ZERO_MEMORY, RESET_EACH_WORD, POSTFIX_PERMUTE, CONTENT_PERMUTE가 각각 전체문자 환산
  `>=0.02 BPC` 악화.
- 네 address 모두 write fraction `>=0.05`, 최대 address fraction `<=0.70`.
- test target 적용질량 `>=0.15`.
- 모든 정확성 문 통과.

하나라도 실패하면 PCBR은 `합성 결속기관`으로만 보존하고 자연 모델·스케일링은 열지
않는다. 결과 뒤 threshold나 address 수를 바꾼 두 번째 PCBR 자연판은 금지한다.

## 주장 경계

통과해도 RWKV/Transformer 우위가 아니다. 자연 저용량 word-start 동조건에서 GLIM
후치주소의 인과적 장기예측 이득이 존재한다는 증거만 된다. 통과해야만 다음 matched
language-model scale 판을 설계한다.

## 계보

- `GLIM4_02_PCBR_SYNTHETIC_CAUSAL_GATE_RESULT_2026-08-27.json`
- `GLIM4_02_PCBR_POST_SYNTHETIC_WHOLE_HISTORY_AUDIT_2026-08-27.md`
- `GLIM4_01_WORD_CONNECTION_BIT_TRANSDUCER_1M.json`
- `GLIM4_01_PERSISTENT_MORPHOLOGY_CONNECTION_TRANSDUCER_1M.json`
- `GLIM4_01_ADAPTIVE_STRUCTURAL_SUFFIX_INDUCTION_1M.json`
