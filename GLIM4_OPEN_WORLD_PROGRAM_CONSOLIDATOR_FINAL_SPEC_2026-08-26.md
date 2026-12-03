# GLIM4 Open Program Consolidator 최종 명세

작성일: 2026-08-26  
알고리즘: `GOPC = GLIM Open Program Consolidator`  
검증 구현: `GLIM3-648 SOCC + GLIM3-667 ICPF`  
상태: `SEALED_OPEN_WORLD_ALGORITHM`

## 1. 최종 정의

GLIM은 장거리 의미상태가 아니라 **학습에 없던 한글도 실행할 수 있는 조립 프로그램**이다.
장거리 문맥은 범용 predictive-state body가 맡고, GOPC는 미관측 입력의 첫 상태입력과 이후
causal identity consolidation만 맡는다.

```text
긴 문맥 h_t                  : generic predictive-state body
미관측 글자 프로그램 phi(x) : GLIM program layer
첫 입력                      : calibrated compositional cold start
반복 입력                    : query-before-observe causal identity consolidation
```

## 2. 실행식

미관측 한글 `x`의 GLIM-58 프로그램을 공유 compiler `C`로 실행한다.

```text
z_program(x) = C(phi(x))
z_cold(x)    = (1-alpha) * z_UNK + alpha * z_program(x)
p_body(y)    = Predict(h_t, z_cold(x))
```

`alpha`는 평가 문자와 겹치지 않는 calibration 문자에서만 고정한다. 이후 같은 raw identity와
remapped context가 causal memory에 충분히 쌓였을 때만 다음 확률을 혼합한다.

```text
query memory before observing y

if matched:
    p(y) = 0.40 * p_body(y) + 0.60 * p_memory(y)
else:
    p(y) = p_body(y)

observe y
update memory
```

40% body floor 때문에 exact memory가 열려도 GLIM cold-start prior가 제거되지 않는다.

## 3. program layer / predictive-state 경계

### GLIM program layer가 소유하는 것

- 학습에 없던 완성형 한글의 초·중·종 조립 주소
- 문자별 learned input row 없이 공유 compiler로 만드는 cold-start state input
- TOKEN 및 빈도대 SHUFFLE보다 나은 미관측 입력 직후의 다음-known-character 확률
- 첫 관측 이후 exact identity memory로 안전하게 인계하는 확률 floor

### generic predictive-state layer가 소유하는 것

- 알려진 문자와 일반 문맥의 의미·연결 통계
- 장거리 선택과 기억
- known-vocabulary output head
- Transformer, RWKV, xLSTM, GRU 등 몸통의 일반 sequence 능력

### 금지하는 확대해석

- GLIM form 자체가 장거리 의미상태를 만든다고 주장하지 않는다.
- full-LM BPC, unseen-output 생성, Transformer/RWKV/xLSTM 우위를 주장하지 않는다.
- causal exact memory의 이득을 GLIM 소유분으로 세지 않는다. 세 팔이 동일 memory를 쓴다.
- 저장·지연·에너지 우위를 주장하지 않는다. GOPC의 완료 근거는 open-world 조립 우위다.

GOPS에서 TRUE lag4~8 gain은 `+0.000965 BPC`, CI가 0을 포함했고 TRUE-SHUFFLE lag1~8
ownership도 `-0.000721 BPC`였다. 따라서 GLIM program의 소유권은 cold-start 경계 밖으로
확장하지 않는다.

## 4. 정확 불변량

1. heldout 한글은 model training input에서 전부 UNK로 remap한다.
2. TRUE/TOKEN/SHUFFLE는 body, head, trainable parameter 수, 초기값, 학습 schedule이 같다.
3. 세 팔의 causal exact-memory 확률은 bit-identical하다.
4. memory는 target 관측 전에 query하고 관측 뒤 update한다.
5. alpha·memory hyperparameter 선택 문자와 final 문자는 겹치지 않는다.
6. final 문자는 이전 604/666 holdout과도 겹치지 않는다.
7. TRUE가 TOKEN/SHUFFLE 각각 `>=0.03 BPC` 및 paired CI 하한 `>0`일 때만 소유권을 인정한다.
8. 외부 pretrained model, weight, embedding, teacher는 사용하지 않는다.

## 5. 봉인 자연증거

40M train pool, 1,200 steps, seq64, 3 independent seeds:

| seed | TRUE BPC | TRUE-TOKEN | TRUE-SHUFFLE |
|---:|---:|---:|---:|
| 667101 | `4.11675` | `+0.10123` | `+0.10623` |
| 667102 | `4.06970` | `+0.14638` | `+0.09781` |
| 667103 | `4.14972` | `+0.07569` | `+0.07172` |
| 평균 | `4.11206` | `+0.10776` | `+0.09192` |

- 3/3 seed가 사전등록 gate 5/5를 통과했다.
- 각 seed final event `1,849`, matched causal-memory rate `94.159%`였다.
- artificial holdout train mass는 `0.21061%`이므로 full-LM 대격차 근거로 쓰지 않는다.
- 코드·의존성·cache SHA는 결과 JSON과 현재 파일이 일치한다.

## 6. 공학적 판정

GOPC는 GLIM의 검증된 슬롯을 정확히 사용한다.

- 닫힌 어휘에서 token ID와 같은 full-code 의미정보를 주장하지 않는다.
- lexical irregularity를 program head로 억지 압축하지 않는다.
- GLIM 형식을 장거리 기억으로 오인하지 않는다.
- 미관측 조립이라는 TOKEN/SHUFFLE가 동일 예산에서 재현하지 못한 경계만 소유한다.

따라서 GOPC는 범용 초고성능 몸통의 대체품은 아니지만, **GLIM program layer와 장거리
predictive-state layer를 분리한 검증 완료 open-world 알고리즘**이다.

## 7. 권위 산출물

- `GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL.py`
- `GLIM3_667_IRREDUCIBLE_COMPOSITIONAL_PRIOR_FLOOR_LOCAL.py`
- `GLIM3_667_ICPF_4X_SEED667101_20260823.json`
- `GLIM3_667_ICPF_4X_SEED667102_20260823.json`
- `GLIM3_667_ICPF_4X_SEED667103_20260823.json`
- `GLIM4_GOPS_40M_SEED4040001_20260826.json`
- `GLIM4_GOPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_OPEN_WORLD_PROGRAM_CONSOLIDATOR_VERIFY.py`

