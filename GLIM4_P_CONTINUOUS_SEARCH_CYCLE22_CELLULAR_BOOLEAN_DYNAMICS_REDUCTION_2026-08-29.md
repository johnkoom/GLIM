# GLIM4-P 연속 이론탐색 22차 — cellular Boolean dynamics 환원

작성일: 2026-08-29  
상태: `CYCLE_22_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_22
```

## 후보

GLIM bit를 binary cell lattice에 직접 주입하고, 모든 위치에서 공유하는 국소 Boolean 법칙의
반복 실행으로 문맥 상태를 운반한다. 다음 bit는 지정 경계 cell에서 읽고 GLIM-C가 합법
출력을 보장한다.

## 형식상 장점

- State: bounded binary lattice
- Write: canonical GLIM literal 직접 주입
- Compose: 동일 local rule의 반복과 cell 충돌
- Read: output boundary의 Boolean 상태
- Credit: next-bit loss에 기여한 causal cone의 rule update
- LegalOutput: exact GLIM grammar projection

learned symbol embedding이나 context별 row는 필요 없다. 그러나 bounded lattice인 이상 유한
Boolean recurrence이며, 새 의미 binding 원리는 local rule 안에서 별도로 생겨야 한다.

## 기존 동일 계열의 직접증거

### Recurrent Bit Lattice 100K

- TRUE: `7.385026 BPC`
- TOKEN: `8.316719 BPC`
- canonical GLIM 소유 신호는 `0.931693 BPC`로 컸다.
- 하지만 이전 GLIM joint보다 `0.295641 BPC` 악화했고 bigram 문도 실패했다.

### GLIM Field Convolution 400K

- TRUE: `7.438887 BPC`
- TOKEN: `8.435635 BPC`
- exact bigram: `5.482390 BPC`

두 판 모두 GLIM bit 위치축과 local shared law를 보존했다. canonical 소유권은 확인됐지만
국소장만으로 lexical/semantic prediction을 회수하지 못했다.

## 문헌 환원

Cellular automaton은 고정 local Boolean rule의 반복으로 보편 계산을 표현할 수 있지만,
자연 bitstream에서 필요한 rule과 binding을 next-loss만으로 발견하는 알고리즘은 따로 주지
않는다. trainable NCA는 통상 recurrent convolutional neural network로 구현되어, 이미 실행한
field-convolution 계열과 계산상 같은 축이다.

## 판정

`BLOCKED_REPEAT__LOCAL_BOOLEAN_LATTICE_HAS_OWNERSHIP_BUT_FAILED_PREDICTIVE_BODY`

CA 차원, neighborhood, lattice 폭, rule table 크기 조정은 반복 실험이다. 다시 열려면 local
law가 아닌 새 binding 생성·선택 원리와 자연자료의 양성 증거가 먼저 필요하다.
