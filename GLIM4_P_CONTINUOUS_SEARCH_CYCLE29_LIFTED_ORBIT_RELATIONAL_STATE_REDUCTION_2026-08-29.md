# GLIM4-P 연속 이론탐색 29차 — lifted orbit 관계상태 환원

작성일: 2026-08-29  
상태: `CYCLE_29_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_29
```

## 성공원인에서 세운 가설

GLIM의 가역 bit frame을 그대로 보존하면서, 이름만 다른 동형 관계들을 하나의 대칭 궤도와
개수로 묶으면 주소-내용 결속을 잃지 않고 장부보다 작게 압축할 수 있다는 가설이다.

## 논문 근거와 경계

- lifted inference는 구별 불가능한 개체군의 대칭을 이용해 grounding 폭발을 줄인다.
  https://proceedings.mlr.press/v161/feldstein21a.html
- 2026 implicit-learning 방식은 renaming-equivalent monomial을 합쳐 bounded-degree SOS를
  polynomial 크기 SDP로 만든다. 그러나 입력은 이미 주어진 first-order 술어, 상수, 지식베이스,
  독립 표본의 partial relational model과 ground query다.
  https://arxiv.org/html/2602.14890
- 저자도 상수와 풍부한 관계영역의 확장성, 낮은 SOS degree 의존, 미검증 empirical scalability를
  한계로 적었다. 일반 lifted inference에는 다항시간 불가능 하한도 있다.
  https://arxiv.org/abs/1204.3255

## 메커니즘 감사

```text
State:       GLIM literal을 붙인 predicate-orbit count / lifted moment
Write:       raw bit span을 entity와 predicate fact로 grounding한 뒤 orbit 갱신
Compose:     독립 블록의 orbit count 합성 또는 lifted join
Read:        현재 query 이름에 조건화한 lifted inference
Credit:      next-choice proper loss와 TRUE-control 차분
LegalOutput: GLIM-C legal branch mask
```

State·Compose는 수학적으로 정의 가능하다. 실패점은 `Write`다.

1. 술어와 entity grounding을 외부에서 주면 raw GLIM-P가 아니라 구조화 DB/논리기관이다.
2. 원시 bit에서 이를 표면 span으로 만들면 exact key 관계장부로 되돌아간다.
3. 규칙으로 학습하면 기존 ILP·anti-unification·program search 계열이다.
4. 신경 semantic parser로 학습하면 dense vector body가 의미를 소유한다.
5. 고유 상수와 관계가 늘면 대칭이 깨져 orbit가 분할되고 grounded ledger 크기로 간다.
6. SOS 구현은 실수 moment matrix와 SDP이므로 bit-native GLIM 상태가 아니다.

## 근본 구조 대조

가역 GLIM code는 literal identity를 정확히 준다. 하지만 이름 대칭은 이미 정의된 관계에서만
성립하며, code 자체가 어떤 bit span이 동일 역할의 개체인지 알려주지는 않는다. 따라서 이
압축은 의미 발견 원리가 아니라 **발견된 관계의 후단 저장 최적화**다.

## 판정

`BLOCKED_NO_RAW_PREDICATE_GROUNDING__LIFTED_STORAGE_NOT_GLIM_P`

lifted orbit는 유효한 GLIM-C 관계 저장법 후보로 남기되 GLIM-P brain 후보로 승격하지 않는다.
다음 탐색은 주어진 술어 없이 raw GLIM 흐름에서 동치류를 만드는 비동형 상태법으로 이어간다.
