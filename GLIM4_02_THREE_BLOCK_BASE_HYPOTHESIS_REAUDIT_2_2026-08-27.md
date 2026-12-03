# GLIM4-02 세 후보 연속 차단 뒤 기본가설 재감사 2

## 판정

`REVISE_BASE_HYPOTHESIS__SEPARATE_PREDICTIVE_ENGINE_FROM_GLIM_OWNERSHIP`

## 연속 차단 3개

1. `Learning-State Machine`: marker-source 회상은 기존 fast-weight/TTT, 음절 조립은
   기존 GLIM compiler로 분해되어 새 알고리즘을 검증하지 못했다.
2. `relational XOR/model state`: XOR 관계는 실제 쓰였지만 canonical TRUE보다 SHUFFLE의
   인과효과가 컸고, 전체 pair 확장도 인접판보다 `0.000054 BPC` 나빴다.
3. `Lie/path signature`: ordered tensor recurrence로 환원되고 58채널 3차 자유 Lie 상태가
   `65,018`차원이라 KPS/TAPES의 상태폭발·canonical 소유권 실패를 반복한다.

## 틀렸던 기본 묶음

```text
새 장거리 기억원리 자체가 canonical GLIM 초중종에서 나와야 하고,
그 몸통이 닫힌어휘 의미예측에서도 TOKEN/SHUFFLE보다 크게 좋아야 한다.
```

이 요구는 두 독립 문제를 억지로 하나로 묶었다.

- 장거리 관계 선택은 일반 sequence-memory 문제다.
- GLIM의 검증된 고유성은 합법 실행문법, 부분조립, 미관측 글자, 일부 국소 공유다.
- 복호 가능한 GLIM code는 character ID보다 의미정보를 더 갖지 않는다.

따라서 glyph 조립구조에서 강한 semantic key가 저절로 나온다는 가설은 틀렸다.

## 스케일 증거

- 100M GLIM4-01: `3.682599 BPC`.
- 같은 시험의 T64 Transformer: `3.245217 BPC`, `+0.437382 BPC` 우위.
- 40M->100M 기울기: GLIM `-0.312392`, T64 `-0.741596`.
- GLIM live table 약 `2.13 GiB`; T64 checkpoint 약 `41.9 MB`.

현재 GLIM4를 더 키우는 것은 격차를 닫지 못하고 저장 빚만 키운다.

## 수정 기본가설

```text
예측기관은 과거 관계를 학습·선택하는 일반 엔진으로 따로 발명한다.
GLIM은 raw program stream, exact joint grammar, compositional sharing을 계속 실행한다.
GLIM 소유권은 의미정보 추가가 아니라 같은 품질의 계산/저장 절감 또는
open-world 조립 우위에서 end-to-end로 판정한다.
```

이 수정은 token/Transformer를 목표나 금지조건으로 삼는다는 뜻이 아니다. 핵심은
GLIM 원리를 의미주소로 과장하지 않고, 실제로 소유하는 계산 역할에 둔다는 것이다.

## 다음 후보 허가조건

다음 실험은 아래를 모두 만족할 때 하나만 연다.

1. 관계 보존·선택 원리가 RWKV/xLSTM/MoM/fast-weight/attention의 단순 재조립이 아니다.
2. GLIM program layer가 그 엔진의 update 수, state 크기, 또는 표본 수를 구성적으로 줄인다.
3. 합성 과제가 외부 marker key 없이 자연 예측오차에서 필요한 관계를 스스로 만들게 한다.
4. 동일 정보·상태비용의 control을 포함한다.
5. 자연시험 전 GPU는 사용하지 않는다.

## 결정

기존 goal은 유지하되, 내부 body마다 canonical GLIM 의미소유권을 강제하는 잘못된 하위가설은
폐기한다. 다음 작업은 `GLIM program layer가 일반 predictive engine의 실제 계산을 줄이는
새 불변량` 한 개를 수식으로 만드는 것이다.

## 근거

- `GLIM4_02_LEARNING_STATE_MACHINE_PRE_EXPERIMENT_CORRECTION_2026-08-27.md`
- `GLIM4_02_XOR_AND_MODEL_STATE_REDUCTION_AUDIT_2026-08-27.md`
- `GLIM4_02_LIE_SIGNATURE_PRE_EXPERIMENT_REDUCTION_2026-08-27.md`
- `GLIM4_01_TRANSFORMER_FAR_HELDOUT_100M_RESULTS.json`
- `GLIM4_BASE_HYPOTHESIS_DIRECTION_AUDIT_2026-08-26.md`

