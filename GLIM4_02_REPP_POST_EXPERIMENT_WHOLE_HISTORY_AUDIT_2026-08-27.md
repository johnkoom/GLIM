# GLIM4-02 REPP 단일실험 후 전체 역사·기본가설 감사

판정: `KILL_REPP_ALGORITHM_GATE`

## 봉인 결과

| 항목 | RAW_STEP | EVENT_JUMP | 판정 |
|---|---:|---:|---|
| held-out BPC | `5.986014` | `9.232238` | EVENT 실패 (`+3.246224`) |
| test recurrent updates | `8,174,272` | `786,560` | `0.096224x` |
| 분석상 recurrent speedup | 기준 | `10.392433x` | 통과 |
| parameter count | `30,288` | `30,288` | 동일 |
| strict reload BPC error | `0` | `0` | 통과 |
| XOR·event-position 복원 | exact | exact | 통과 |

두 팔은 같은 corpus/split, seed, parameter count, optimizer, epoch 수를 썼다. RAW는 RTX
3060 Ti, EVENT는 RTX 3060에서 병렬 실행했으므로 실제 시간비는 하드웨어가 달라 공식
속도비로 쓰지 않는다.

## 무엇이 성립했나

`b_t = h_t XOR e_t`와 event gap만으로 원래 GLIM bit stream을 정확히 복원할 수 있다.
held-out event rate는 `0.096230`이므로 비싼 recurrent update를 약 10분의 1로 줄이는
시계 자체도 실제다.

## 왜 실패했나

측정된 직접 원인은 품질이다. EVENT는 연산을 줄였지만 RAW보다 `3.246224 BPC` 나빠
봉인 허용치 `+0.05`를 크게 넘었다.

구조적 해석은 다음과 같다.

1. RAW state는 정답·오답을 막론하고 모든 GLIM bit의 phase, confidence, hard path,
   rolling context를 차례로 받는다.
2. EVENT state는 오류 지점만 받는다. 두 오류 사이의 긴 정상 경로는 gap 숫자로만
   바뀌며, 그 구간에서 변한 predictor trajectory가 learned state에 들어오지 않는다.
3. 따라서 다음 오류시간은 단순한 event-only renewal process가 아니다. 같은 gap 과거라도
   중간 GLIM 경로가 다르면 다음 hazard가 달라질 수 있는데 현재 EVENT state는 이를
   구별하지 못한다.

이는 이번 봉인 구현의 실패 원인에 대한 가장 강한 설명이다. 다만 event 표현 자체의
정보이론적 불가능이나 추가 학습으로도 절대 회복 불가능하다는 증명은 아니다.

## 전체 실패사와 합친 판정

- 거대 suffix 장부는 문맥을 버리지 않아 품질은 냈지만 저장량이 폭증했다.
- REPP는 반대로 저장·update를 크게 줄이면서 문맥 전이 정보를 너무 많이 버렸다.
- 기존 fast/slow binary state, surprise-gated write, frozen-state stateless decoder,
  shared-operator composition은 모두 이 누락을 메우는 즉시 떠오르는 수리안이지만 이미
  실행·감사된 계보다. 이름만 바꿔 재실험하지 않는다.
- RWKV·xLSTM이 살아남은 공통 이유와도 맞는다. 입력 흐름마다 predictive state를
  계속 운반한다. SNN도 침묵 구간 동안 필요한 상태가 보존·진화해야 하며, 사건만 남긴다고
  의미상태가 저절로 생기지 않는다.

## 기본가설 재판정

`GLIM bit flow에서 의미 예측상태를 학습할 수 있다`는 기본가설은 이번 결과로 반증되지
않았다. 반증된 것은 `오류 사건만으로 상태시계를 축약해도 품질이 거의 보존된다`는
보조가설이다.

다음 실험은 열지 않는다. 다음 후보는 **관측을 삭제하지 않으면서 여러 GLIM bit 전이를
한 번에 합성하는 새로운 충분상태 인수분해**를 먼저 수식으로 제시하고, 기존 fast/slow,
SSM/RWKV scan, shared operator 계보로 환원되지 않음을 증명해야 한다. 그 전에는 GPU를
더 태우는 것이 연구가 아니라 전기난로다.

## 근거

- 계약: `GLIM4_02_RESIDUAL_EVENT_POINT_PROCESS_CONTRACT_2026-08-27.md`
- 코드: `GLIM4_02_RESIDUAL_EVENT_POINT_PROCESS_LOCAL.py`
- RAW: `GLIM4_02_REPP_RAW_STEP_10M_2026-08-27.json`
- EVENT: `GLIM4_02_REPP_EVENT_JUMP_10M_2026-08-27.json`
- 최종 감사: `GLIM4_02_REPP_AUDIT_10M_2026-08-27.json`
