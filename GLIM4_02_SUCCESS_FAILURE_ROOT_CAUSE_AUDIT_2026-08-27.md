# GLIM4-02 성공·실패 근본 원인 감사

작성일: 2026-08-27  
판정: `SUCCESS_REQUIRES_LEARNED_PREDICTIVE_RELATION__GLYPH_BITS_ARE_NOT_SEMANTIC_ADDRESSES`

## 한 줄 결론

RWKV와 xLSTM이 성공한 이유는 GLIM 비트 자체가 의미를 줘서가 아니라, 말뭉치에서 배운
문맥 관계를 상태에 압축하고 다시 읽는 연산이 있었기 때문이다. PLSB SNN은 GLIM 조립과
정확히 맞는 합성과제에서는 성공했지만 자연 의미의 내용선택은 실패했다. 반복 실패의 공통
원인은 초중종의 글자 조립규칙을 주제·역할·원인 같은 의미 주소로 바로 승격한 것이다.

## 1. SNN: 무엇이 성공했고 무엇이 실패했나

### 성공한 범위

`GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL.py`의 PLSB는 별도 RWKV/GRU 없이 선택비트를
직접 받아 막전위·적응·재귀 스파이크 상태로 81선택사건을 운반했다.

- 15,547 params.
- held-out 초·중성 미관측 조합 TRUE `5.311710 BPC`.
- SHUFFLE `30.219795`, 목표 직전 RESET `13.624532 BPC`.
- 동파라미터 RWKV time-mix `6.547867 BPC`; PLSB가 `+1.236157 BPC` 우수.
- RESET 악화 `+8.312822 BPC`: 먼 상태를 실제 사용했다.
- GPU 속도는 RWKV가 `2.30x` 빨랐다.

이 성공의 소유분은 `지속 상태 + canonical 성분조립 + 미관측 조합 일반화`다. 자연어,
일반 SNN 우위, 전력 우위 증거는 아니다.

### 실패한 범위

가변 위치의 marker-source 내용선택으로 바꾸자 exact BPTT까지 써도 TRUE `7.056074`,
동결 몸통 `6.715636 BPC`였다. marker 둘을 제거하면 오히려 `0.293252 BPC` 좋아졌다.

근본 원인은 additive state가 source 내용은 운반하지만 `어떤 marker가 어느 source를
선택했는가`라는 결합관계를 보존하지 못한 것이다. 초기 성공은 marker 의미가 아니라 고정
위치로도 풀 수 있었다. 따라서 초기 GLIM2 LIF 실패와 이번 실패를 같이 보면 다음이 확정된다.

```text
스파이크 여부 자체는 해답이 아니다.
관계가 상태에 보존되고 현재 문맥이 그 관계를 선택할 수 있어야 한다.
```

## 2. RWKV: 왜 자연어에서 성공했나

RWKV time-mix는 채널별로 감쇠된 분자·분모 통계를 누적하고 현재 gate로 읽는다.

```text
num_t = decay * num_(t-1) + exp(k_t) * v_t
den_t = decay * den_(t-1) + exp(k_t)
read_t = sigmoid(r_t) * num_t / den_t
```

이 구조는 조사·어미·띄어쓰기·국소 어순처럼 반복 빈도가 높은 글자 통계를 고정 크기
상태로 싸게 학습한다. `s=log2(half-life)`로 시간척도를 열자 5~50 token lane이 약 1%에서
39.5%로 늘고 3시드 BPC가 `+0.0347/+0.0306/+0.0270` 좋아졌다.

그러나 GLIM30 입력 대조에서 random fixed feature가 GLIM보다 좋았고, GLIM31에서는 LIF를
제거한 판이 `8.73 -> 8.58`, `8.74 -> 8.57 PPL`로 좋아졌다. 따라서 RWKV의 자연어 성공을
GLIM 고정 기하나 SNN 소유로 세면 틀리다. 성공 소유자는 학습 가능한 연속 사영, 안정된
시간상태, 다층 MLP다.

RWKV의 한계는 여러 과거 사건이 같은 채널 통계에 겹쳐 특정 사건을 내용으로 다시 고르기
어렵다는 점이다.

## 3. xLSTM: 왜 RWKV보다 좋아졌나

mLSTM은 벡터 누적 대신 key-value 관계를 행렬에 쓴다.

```text
C_t = f_t C_(t-1) + i_t k_t v_t^T
read_t = q_t^T C_t / normalizer
```

현재 query가 과거 key와 맞는 value를 선택하므로 RWKV보다 관계 충돌이 적다. 동일 50M,
T256에서 RWKV `3.408969` 대 mLSTM `3.322930 BPC`, 이득 `+0.086039`였다. front 이득은
약 `0.046`, back 이득은 `0.071 CE`라 문맥이 쌓일수록 차이가 커졌다. 6층에서 12층으로
늘린 공정 ls0 비교도 `3.221886 -> 약 3.1301 BPC`로 좋아졌다.

다만 mLSTM은 50M 비교에서 약 18% 더 많은 파라미터였고 GLIM-vs-random 상호작용은
검증되지 않았다. 따라서 xLSTM은 현재 `GLIM에 특별한 뇌`가 아니라 `더 강한 일반 관계
기억 몸통`으로 분류한다.

## 4. Muon XL: 알고리즘 성공이 아니라 최적화 절편 성공

136은 같은 H768x12 mLSTM 몸통과 같은 102,174,855 params에서 optimizer만 Hybrid Muon으로
바꿨다. 50M은 봉인 AdamW보다 `+0.064695 BPC`, 100M은 `+0.052864 BPC` 좋았다.

하지만 50M→100M 하락은 Muon `0.145750`, XL `0.157581`, Transformer `0.255370 BPC`로
기울기가 더 약했다. 즉 Muon은 큰 행렬의 학습조건을 개선해 절편을 내렸지만 기억 원리나
GLIM 소유 알고리즘을 만들지는 않았다.

## 5. GLIM 전용 후보들이 반복 실패한 공통 원인

### 5.1 글자 조립주소를 의미주소로 착각

- PCBR: postfix 주소가 두 cell에 `99.99%` 가까이 붕괴하고 full gain `-0.000105 BPC`.
- GAST: jong/phase를 push/pop으로 썼지만 적용질량 `0.027%`, gain `-0.000016 BPC`.
- GBSR: generic recurrence는 TF를 `+0.585352 BPC` 이겼지만 GLIM 소유분은 `+0.002154`; TOKEN과
  SHUFFLE이 TRUE보다 좋았다.
- KPS/TAPES: tensor recurrence 자체는 강했지만 TOKEN이 canonical TRUE보다 좋았다.

초중종은 글자를 합법적으로 조립하는 규칙이다. 자연문에서 주제·대상·원인의 여닫기나
조회주소를 직접 알려 주지 않는다.

### 5.2 저장은 했지만 query가 없음

CELC·PCBR·GRBE 계열은 과거 비트나 content를 운반했다. 그러나 현재 문맥이 과거의 무엇을
필요로 하는지 고르는 query가 없거나, marker-source 결합이 state에서 사라졌다. 더 오래
보존하거나 cell을 늘리면 포화·충돌·장부 크기만 늘어난다.

### 5.3 credit 문제가 아니라 state algebra 문제인 경우가 많음

GRBE는 BPTT 없는 eligibility가 실패했지만 exact surrogate-BPTT로 바꿔도 marker 사용이
회복되지 않았다. 따라서 긴 gradient만 연결하면 된다는 가설도 반증됐다. 필요한 관계를
상태가 애초에 보존하지 않으면 정확한 credit도 살릴 수 없다.

### 5.4 독립 비트 출력은 음절 공동분포를 잃음

초·중·종이나 58비트를 독립 BCE로 내면 합법성·상관·빈도 경쟁이 깨진다. 최종 출력은
legal prefix chain 또는 전체 음절 joint probability로 정규화돼야 한다.

### 5.5 표와 cache는 품질을 올려도 뇌가 아님

observed-successor Q3/XNOR cache 489A는 독립 검증에서 base 대비 `+0.058049 BPC`를 얻었고
packed exact audit도 통과했다. 그러나 key는 이미 학습된 512-wide hidden이고 value는 관측된
다음 token이다. raw GLIM induction의 소유분은 450에서 `+0.005107 BPC`뿐이었다. recursive
dual-write는 `-0.926570 BPC`, full binary attention body는 clean보다 `-0.147681` 또는
`-1.037891 BPC` 나빴다.

따라서 489A는 유효한 범용 cache baseline으로 보존하되 GLIM 발명이나 독립 뇌로 승격하지
않는다.

## 6. 성공·실패를 동시에 설명하는 필요조건

새 후보는 네 조건을 한 식에서 만족해야 한다.

1. `보존`: 과거의 내용뿐 아니라 주소-내용 관계가 state에 분리돼 남아야 한다.
2. `선택`: 현재 흐름이 학습된 query를 만들고 필요한 과거 관계만 읽어야 한다.
3. `학습`: 선택과 쓰기에 안정된 credit가 가야 하며, state가 관계를 버린 뒤 gradient로
   복구하려 하면 안 된다.
4. `출력`: 모든 선택비트가 하나의 합법 GLIM 음절 공동분포를 만들어야 한다.

여기에 GLIM 소유권을 주장하려면 TRUE가 길이·빈도·용량 일치 SHUFFLE/TOKEN보다 좋아야
한다. 그렇지 않으면 좋은 일반 뇌일 뿐이다.

## 7. 다음 가설에 대한 금지선

- LIF/decay/폭/LR 조정으로 SNN 재시험 금지.
- postfix, jong, phase를 자연 의미역 주소로 재사용 금지.
- outer-product, fast-weight, attention, cache, suffix ledger의 이름만 바꾼 재시험 금지.
- 489A cache를 더 크게 만드는 작업은 발명 목표에서 제외.
- 새 state algebra가 기존 세 계열(고정상태 압축, 과거 재조회, 주소별 장부)과 실제로 다른지
  식으로 먼저 증명하기 전 GPU 실험 금지.

## 근거 파일

- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM4_02_PLSB_POST_SYNTHETIC_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_02_PLSB_VS_RWKV_MATCHED_POST_AUDIT_2026-08-26.md`
- `GLIM4_02_GRBE_EXACT_CREDIT_CEILING_POST_AUDIT_2026-08-27.md`
- `GLIM4_02_PCBR_NATURAL_WORDSTART_POST_AUDIT_2026-08-27.md`
- `GLIM4_02_GAST_NATURAL_SCOPE_POST_AUDIT_2026-08-27.md`
- `GLIM3_696_GBSR_판정.md`
- `GLIM3_700_KPS_FUSED_CUDA_판정.md`
- `GLIM3_701_TAPES_판정.md`
- `_glim3_489a_local/glim3_489a_results.json`
- `_glim3_491s_local/glim3_491s_results.json`
- `_glim3_496p_local/glim3_496p_results.json`
- `_glim3_497p_local/glim3_497p_results.json`
- `glim_113_mixer_xlstm_results.json`
- `glim_136_hybrid_muon_results.json`
- `glim_137_hybrid_muon_100m_results.json`
