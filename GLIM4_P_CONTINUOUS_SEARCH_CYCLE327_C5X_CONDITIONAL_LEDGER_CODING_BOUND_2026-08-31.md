# GLIM4-P continuous search — Cycle 327

작성일: 2026-08-31  
판정: `NO_NEW_PREDICTIVE_HYPOTHESIS__C5X_CONDITIONING_IS_FAILED_FUSION_OR_STORAGE_CODEC`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
```

## 질문

Cycle326에서 확인한 C5X 국소 GLIM 법칙을 LCC/SDTL 장부 posterior의 조건부 부호기 또는
독립 예측레일로 쓰면, 성공한 `학습기=공유법칙, 장부=예외` 분리가 새 GLIM-P 후보가 되는가?

## 두 가능한 사용법

### 1. 예측 확률에 C5X를 섞는다

```text
p = mix(p_LCC, p_C5X)
```

이 계열은 이미 세 방식으로 반례가 있다.

- Order64+aligned forest fusion: TRUE test가 base보다 `-0.031760 BPC` 악화.
- SLL: exact LCC와 구조학습기를 결합했지만 TRUE에서 LCC weight가 전 support bin `1.0`,
  best parent 대비 이득 `0`.
- GRB: LCC miss에서 C5X residual을 썼지만 TRUE가 `-0.007045 BPC` 악화.

C5X full cross-fit forest가 위 구조학습기와 완전히 같은 구현은 아니다. 그러나 새로운 State,
Write, Compose, Read가 없이 mixture weight만 바꾸므로 비동형 알고리즘이 아니라 봉인된 output
fusion의 인접 변형이다.

### 2. 예측은 그대로 두고 posterior를 C5X 조건부로 부호화한다

```text
stored value = code(p_LCC | p_C5X)
decoded p    = exact p_LCC
```

conditional entropy가 낮다면 frozen value bytes는 줄 수 있다. 하지만 literal 64-bit 주소는
그대로 남고, decoder는 같은 key가 재출현할 때만 값을 읽는다. 이는 Cycle206의 long-fallback
residual value codec에서 fallback을 C5X로 바꾼 공학 변형이다.

예측확률과 BPC를 그대로 보존하면 새 prediction law가 아니고, 근사복원으로 BPC를 바꾸면
static `key -> posterior residual` 학습이 되어 LPCO/RPBT 계열로 돌아간다.

## 성공원인 감사

```text
보존됨:
  C5X의 local aligned GLIM signal
  LCC의 exact evidence
  SDTL/RPPER의 address/value separation
  GLIM-C legal output

생기지 않음:
  source 사건에서 관계주소 birth
  later query가 같은 주소를 독립 재생성
  relation row의 segment Compose
  nonlocal credit assignment
```

## 여섯 메커니즘

| 항목 | mixture | conditional codec |
|---|---|---|
| State | 기존 LCC+C5X 병렬상태 | 기존 literal key+C5X side information |
| Write | 각 부모를 따로 학습 | exact LCC count 저장 |
| Compose | 부모 장부/forest 별도 합성 | codec rebuild 필요 |
| Read | 같은 현재 context의 두 확률 혼합 | literal key 재출현 때 exact 값 복호 |
| Credit | calibration mixture | storage code length |
| LegalOutput | GLIM-C 통과 | GLIM-C 통과 |

둘 다 nonlocal relation의 새로운 Write/Read 대수를 만들지 않는다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  C5X는 GLIM proper-part의 국소 규칙, LCC는 literal context 증거다.

형식:
  조건부 값 부호는 value entropy를 줄일 수 있어도 query-answer 함수의 주소정보를 없애지 못한다.

공학:
  codec oracle은 A 분기의 선택적 후속이 될 수 있으나 P의 예측기관은 아니다.

금지:
  C5X mixture weight 재튜닝, miss/support bin 변경, C5X-conditioned posterior를 의미상태라 부르기.
```

## 최종 판정

```text
맞음:
  C5X를 side information으로 한 장부 value codec은 저장공학 가설로는 성립 가능하다.

틀림:
  그것이 literal 주소 없이 의미관계를 선택 읽는 새 predictor라는 주장.

판정:
  NO_NEW_PREDICTIVE_HYPOTHESIS
```

## 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE326_C5X_LOCAL_LAW_REAUDIT_2026-08-31.md`
- `GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_1M.json`
- `GLIM4_B_SLL_1M_VERDICT_2026-08-30.md`
- `GLIM4_GRB_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_LPCO_POST_ORACLE_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE206_LONG_FALLBACK_RESIDUAL_LITERAL_VALUE_AUDIT_2026-08-30.md`
