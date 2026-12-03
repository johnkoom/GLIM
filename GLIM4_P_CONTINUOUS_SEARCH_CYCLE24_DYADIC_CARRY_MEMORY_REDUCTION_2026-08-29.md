# GLIM4-P 연속 이론탐색 24차 — dyadic carry memory 환원

작성일: 2026-08-29  
상태: `CYCLE_24_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_24
```

## 후보

prefix를 이진수 자리올림처럼 길이 `1,2,4,...`인 최대 `O(log t)`개 block으로 유지한다.
새 GLIM program이 오면 같은 크기 block 둘을 합치고, 각 block은 bit-native transducer
summary만 보존한다.

- State: dyadic block summary forest
- Write: 새 GLIM literal block 삽입과 carry merge
- Compose: 두 summary의 ordered merge
- Read: 모든 scale summary가 legal branch에 주는 증거
- Credit: next-choice loss를 merge tree에 귀속
- LegalOutput: GLIM-C exact grammar

per-event KV 대신 logarithmic block만 남긴다는 점은 공학적으로 매력적이다.

## 수학적 환원

summary 결합 `o`가 associative이고 Read 전에 block을 하나로 fold한다면

```text
q(prefix) = q(x1) o q(x2) o ... o q(xt)
```

이므로 dyadic forest는 단일 finite monoid state와 정보적으로 동일하다. 시간 분할은 계산
순서만 바꾸고 새 기억을 만들지 않는다.

Read가 scale별 block을 따로 본다면 state는 `O(log t)`개 주소를 가진 context-growing
hierarchical cache다. 이 경우 fixed-state no-go는 피하지만 새로운 binding law 없이 단순히
과거 요약을 scale별로 저장한다.

결합이 associative하지 않다면 결과는 고정 balanced-tree neural/symbolic composer이며,
어떤 tree node를 어떤 관계로 요약할지라는 기존 grammar induction 문제가 남는다.

## 로컬 실패계보

- GIRH: local/patch/global 정보율 계층은 새 의미뇌가 아니라 generic multiscale architecture.
- Hierarchical 128-bit flow 10M: parent 대비 `0.047989 BPC`, control margin도 `0.10` 미달.
- Phase-tied multiscale circuit 1M: gain은 있었지만 SHUFFLE/TOKEN margin이 각각
  `0.089733/0.092700 BPC`로 문턱 미달.
- multiscale bit-law composer: far 증거의 직접 제거 CI가 열리지 않음.

## 판정

`BLOCKED_REPEAT__ASSOCIATIVE_CASE_IS_FINITE_MONOID__SEPARATE_SCALE_CASE_IS_HIERARCHICAL_CACHE`

dyadic scheduling만으로는 비동형 상태 불변량이 생기지 않는다. 다시 열려면 scale summary가
canonical GLIM에서만 예측 충분통계가 된다는 새로운 자연 증거가 필요하다.
