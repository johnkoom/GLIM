# GLIM4-P 연속탐색 Cycle 218 — 호응구문 양방향 route와 value carrier 감사

날짜: 2026-08-30  
판정: `TWO_SIDED_SURFACE_ROUTE_EXISTS__CARRIES_FINITE_RELATION_TYPE_NOT_ARBITRARY_CONTENT`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 감사 대상

Cycle217의 `A_z,B_z`가 자연 원문에 실제로 있는지 호응구문·상관표현·paired delimiter를 본다.

```text
만약 ... -(으)면
비록 ... -지만
아무리 ... -아/어도
열기 delimiter ... 닫기 delimiter
```

이들은 앞 표식에서 작은 상태를 쓰고 뒤 표식 또는 미완료 stack에서 같은 상태를 읽을 수 있다.
따라서 two-sided surface route 자체는 허구가 아니다.

## 언어학적 양성과 한계

한국어 `-지만` corpus 연구는 국소 절 연결뿐 아니라 discourse 차원의 global connection도 빈번하며,
해석은 함께 나오는 표현과 합성된다고 보고한다. Cycle119도 연결어미 occurrence가 raw 절경계와
후행 관계방향을 함께 만드는 자연 seed임을 이미 보존했다.

그러나 같은 표식은 explicit contrast, expectation denial, hedge, idiom 등 여러 기능을 가진다.
즉 표면 marker는 작은 relation-type prior이지 현재 선행절의 구체 내용이나 참조 대상을 유일하게
인코딩하지 않는다.

## 두-이력 반례

같은 호응쌍 `z=조건`을 가진 서로 다른 내용 `A,B`를 둔다.

```text
만약 A라면 ...
만약 B라면 ...

route(A) = route(B) = CONDITION
```

finite route만 남기면 같은 later prefix에서 두 state가 충돌한다. 정답이 `A`와 `B`의 내용에 따라
달라지는 경우를 구별하려면 별도 value carrier가 필요하다.

```text
relation type z: 작은 rule bank로 보존 가능
content value v: exact ledger / dense summary / learned symbolic transform 중 하나 필요
```

paired delimiter도 동일하다. unmatched opener는 closing symbol을 예측하는 stack route는 만들지만,
delimiter 내부의 임의 content를 이후 query에 맞춰 읽는 법은 만들지 않는다.

## 상태대수 환원

```text
State:
  현재 열린 finite correlative/delimiter type + GLIM-C state.

Write:
  A_z 표식에서 z를 활성화.

Compose:
  finite transition monoid 또는 bounded/stack delimiter composition.

Read:
  B_z/미완료 close 위치에서 z-conditioned legal branch prior.

Credit:
  marker/ending next-bit NLL.

LegalOutput:
  GLIM-C legal normalization.
```

이 메커니즘은 `TSL/DFA/weighted pushdown + connective table` 안에 있다. content `v`까지 exact로 붙이면
clause ledger, learned summary면 vector/latent state, symbolic rewrite면 transducer/program search다.

## Cycle104 paired signal과 합치기

Cycle104는 explicit definition route가 실제로 양방향 replay까지 성공했음을 보였지만 strict upper mass가
`0.0291447%`로 5% 문턱의 `1/171.56`이었다. 호응구문은 definition보다 넓을 수 있으나 전달하는 것은
주로 finite relation type이다. 두 결과를 합치면 현재 자연 paired signal은 다음처럼 갈린다.

```text
고질량 가능: relation-type route, 그러나 arbitrary value 없음
value까지 명시: exact replay 가능, 그러나 희소하고 TOKEN-invariant
```

## 강화된 route 관문

Cycle217의 two-sided anchor만으로는 부족하다. 앞으로는 다음 네 칸이 함께 있어야 한다.

```text
A_z: source-side observable route witness
V:   source occurrence에서 보존할 content value
B_z: query-side observable inverse witness
M:   B_z가 V의 bounded candidate row를 재생성하는 match law
```

이를 `value-bearing two-sided route`로 부른다. `V` 없이 relation type만 있는 후보는 general predictor가
아니라 작은 문법 feature module로만 분류한다.

## 글림 근본·형식·공학 판정

```text
근본:
  연결어미 allomorph와 delimiter는 raw GLIM literal/합법 경계로 검출 가능하다.

형식:
  paired surface type은 distance를 건너뛸 수 있지만 finite relation quotient다.
  서로 다른 content history를 구별하는 left-inverse가 없다.

공학:
  작은 bit state와 rule table로 싸게 구현 가능하나 전체 LM 이득은 별도 미확인이다.
  arbitrary content를 붙이면 ledger bits를 반드시 합계에 센다.

GLIM 고유분:
  coda-conditioned allomorph를 unseen stem에서도 재사용하는 local factor.

generic 부분:
  correlative DFA/stack, connective class, exact clause ledger.
```

## 판정

```text
맞음:
  자연언어에는 raw 표면만으로 양방향 route를 만드는 paired event가 있다.

틀림:
  그 route type만으로 선행 content를 later query에 선택적으로 읽을 수 있다.
  먼 marker를 건넌다는 이유만으로 새 일반 기억대수가 된다.

미확인:
  raw GLIM에서 `A_z,V,B_z,M`을 함께 만들고 natural mass >=5%, matched gain >=0.03 BPC를 내는 현상.
```

호응쌍·delimiter만의 코드/튜닝은 열지 않는다. 다음 탐색은 paired marker가 아니라 **query가 source value의
주소를 재생성하는 법**에 집중한다.

## 1차 출처

- Lee, *A corpus-based study on contrast and concessivity of the connective -ciman in Korean*:
  https://doi.org/10.1075/prag.20042.lee
- Jardine & Heinz, *Learning Tier-based Strictly 2-Local Languages*:
  https://aclanthology.org/Q16-1007/

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE97_TSL_FINITE_QUOTIENT_CORRECTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE104_NATURAL_PAIRED_SIGNAL_MASS_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE119_CONNECTIVE_ALLOMORPH_BOUNDARY_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE120_CONNECTIVE_RELATION_MEMORY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE217_TWO_SIDED_ANCHOR_ROUTE_AUDIT_2026-08-30.md`
