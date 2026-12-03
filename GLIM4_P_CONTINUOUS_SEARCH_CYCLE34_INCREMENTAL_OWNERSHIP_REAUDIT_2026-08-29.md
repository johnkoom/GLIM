# GLIM4-P 연속 이론탐색 34차 — 증분 소유권 재감사

작성일: 2026-08-29  
상태: `CYCLE_34_AUDIT_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_34
```

## 교정한 오류

서로 다른 code arm의 최종 BPC 차이는 부모 baseline 차이를 포함한다. 따라서 다음부터
`SHUFFLE full BPC - TRUE full BPC`를 새 모듈의 GLIM 소유권으로 읽지 않는다.

```text
module ownership(TRUE vs CONTROL)
  = (base_TRUE - full_TRUE) - (base_CONTROL - full_CONTROL)
```

## 전 결과 재검색

`arms.TRUE/SHUFFLE/TOKEN`과 공통 `gain_over_base_bpc`를 가진 저장 JSON 34개를 읽기 전용으로
재계산했다. 가장 큰 양성은 canonical labeled-address 10M이었다.

| arm | base BPC | full BPC | module gain |
|---|---:|---:|---:|
| TRUE | 4.348496 | 4.244488 | 0.104007 |
| SHUFFLE | 4.412899 | 4.343280 | 0.069619 |
| TOKEN | 4.365397 | 4.338243 | 0.027154 |

증분 소유권은 TRUE-SHUFFLE `+0.034388`, TRUE-TOKEN `+0.076854 BPC`다. 그러나 분해하면
장거리 labeled-address 자체의 증분은 TRUE `0.028017`, SHUFFLE `0.028370`, TOKEN
`0.016629`다. TRUE-SHUFFLE 장거리 소유권은 `-0.000353 BPC`다. 양성분은 현재 글자의
near raw bit와 canonical coarse label에서 나왔지 새 장거리 상태에서 나오지 않았다.

phase-tied multiscale도 같은 착시였다. 전체 module gain은 TRUE `0.209465`, SHUFFLE
`0.242588`, TOKEN `0.135896`; 장거리 증분은 `0.030476/0.030317/0.025793`으로 TRUE의
SHUFFLE 우위가 `0.000159 BPC`뿐이다.

## 장거리 양성 흔적 재검사

persistent resonance는 local 대비 TRUE `0.107009 BPC`를 만들었지만 TOKEN도
`0.099865`를 얻어 고유분은 `0.007144`뿐이었다. phase track 일치와 exact raw-copy 제거를
동시에 건 후속판의 matched-local 순이득은 `0.001117 BPC`로 붕괴했다.

따라서 현재 저장 결과에서 확인된 인과분리는 다음뿐이다.

```text
canonical GLIM structure -> 현재 legal output/sample sharing에는 작은 양성
persistent offset track  -> 강한 generic sequence copying
canonical long binding   -> 검출된 큰 양성 없음
```

## 봉인 규칙

1. 절대 arm BPC margin을 새 모듈 소유권으로 다시 보고하지 않는다.
2. GLIM-P 상태 후보는 반드시 `incremental TRUE gain - incremental CONTROL gain`으로 본다.
3. local/near/output 성분과 far/nonlocal/state 성분을 분리하지 못한 결과는 후보 근거가 아니다.
4. canonical label과 persistent copier의 단순 결합은 이미 후속 구조판에서 실패했으므로 재실험하지 않는다.

## 판정

`NO_POSITIVE_NONLOCAL_GLIM_STATE_FOUND__LOCAL_OUTPUT_AND_GENERIC_COPY_SEPARATED`

이는 연구 종료가 아니다. 코드·학습·GPU 관문만 닫은 채 비동형 상태 불변량 탐색을 계속한다.

## 근거

- `GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_1M.json`
- `GLIM4_01_CANONICAL_LABELED_ADDRESS_REPLICATION_1M_50K.json`
- `GLIM4_01_CANONICAL_LABELED_ADDRESS_SCALE_10M.json`
- `GLIM4_01_PHASE_TIED_MULTISCALE_BITFLOW_CIRCUIT_1M.json`
- `GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_10M_AUDIT.json`
- `GLIM4_01_COUNTERFACTUAL_PERSISTENT_STRUCTURAL_TRACK_10M_RESONANCE.json`
- `GLIM4_01_COUNTERFACTUAL_PERSISTENT_STRUCTURAL_TRACK_10M_LOCAL_CONTROL.json`
