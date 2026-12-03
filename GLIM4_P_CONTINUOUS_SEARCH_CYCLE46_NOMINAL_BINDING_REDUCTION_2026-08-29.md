# GLIM4-P 연속 이론탐색 46차 — nominal/name-binding 상태 환원

작성일: 2026-08-29  
상태: `DUPLICATE_OF_CYCLE35_CAUGHT_BEFORE_CODE__NOT_COUNTED_AS_NEW_FRONTIER`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_46
```

## 중복 정정

이 후보는 `CYCLE35_REGISTER_OPERATOR_PARSE_REDUCTION`의 첫 항목과 같은 nominal/register
상태대수다. 새 이론 성과나 새 실패로 세지 않는다. 코드·학습·GPU는 실행하지 않았고,
앞으로는 전체 cycle 계보 대조를 후보 생성보다 먼저 수행한다.

## 후보

무한한 GLIM 문자열 identity를 각 값 그대로 외우지 않고, 이름 치환에 불변인 orbit와
`fresh / equal-to-register-i / bind` 관계만으로 유한하게 표현하는 nominal transducer.

이 후보는 다음 양성 원리를 노린다.

- 주소와 내용을 평균내지 않고 name register로 분리한다.
- lexical identity가 바뀌어도 같은 binding 법칙을 재사용한다.
- OOV 이름을 별도 embedding 없이 raw GLIM bitstring으로 운반한다.
- 현재 query와 register equality가 필요한 과거 이름만 선택한다.

## 6개 기구

```text
State:
  유한 control orbit + 현재 support가 되는 이름 register들 + GLIM-C parser state.

Write(address, value):
  bind 표시가 난 입력에서 fresh GLIM name을 address register에 넣고 relation value를 씀.

Compose:
  control transition 합성 뒤 이름 충돌을 alpha-renaming하고 support를 결합.

Read(query, state):
  query name이 어떤 register와 같은지 또는 fresh인지 검사해 해당 transition을 선택.

Credit:
  다음 legal branch 오차로 control transition과 bind/read 법칙을 선택.

LegalOutput:
  GLIM-C prefix-free grammar 안의 합법 공동분포만 출력.
```

## 문헌의 실제 양성 범위

- nominal automata는 무한 alphabet을 이름 치환에 대한 유한 orbit로 표현하고 explicit
  name binding과 freshness를 다룬다. https://arxiv.org/abs/1603.01455
- active learning으로 nominal automata를 학습하는 알고리즘도 있다.
  https://arxiv.org/abs/1607.06268
- 최근 확장은 register 수나 control을 늘리면 일반 register automata의 reasoning이
  어렵거나 undecidable해져 제한이 필요하다고 명시한다.
  https://arxiv.org/abs/2408.03658

## 환원 감사

1. 문헌의 `bind`, 이름 경계, equality query는 입력 형식으로 주어진다. raw 자연어는
   어떤 GLIM substring이 새 entity이고 어느 occurrence가 같은 entity인지 주지 않는다.
2. binder를 외부에서 주면 기존 definition/speaker/turn 실험의 명시주소 성공과 같다.
3. binder를 GLIM이 찾아야 하면 morphology/parser/substitution address discovery 문제로
   되돌아간다.
4. `k`개 register는 열린 이름 중 `k`개만 exact recall하는 fixed-register memory다.
   `k`를 문맥과 함께 늘리면 이름 장부다.
5. equality/freshness는 이름 치환 불변이므로 canonical GLIM이 아니라 TOKEN에서도 동일하다.
6. raw bitstring 내부 조립을 equality 대신 쓰면 어떤 부분구조가 동일 entity를 뜻하는지
   다시 canonical semantic-law 가정을 요구하며, 그 질량은 이미 작게 측정됐다.
7. nominal automata learning의 membership/equivalence-query teacher는 passive next-bit
   자연자료에 없다.

## 합성 반례

`A`에서 register 1에 이름 `x`, `B`에서 register 1에 이름 `y`를 독립적으로 쓴 상태만
받으면 `x=y`였는지 알 수 없다. exact Compose에는 실제 support identity 또는 alpha-renaming
map을 함께 넘겨야 한다. map을 버리면 관계가 소실되고, 남기면 경계별 이름 장부다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  raw GLIM bitstring을 OOV name payload로 운반할 수 있으나 binder는 제공하지 않는다.

형식 계약:
  alpha-equivalence와 legal GLIM output은 정확히 유지 가능하다.
  독립 상태 합성에는 support correspondence가 추가로 필요하다.

공학 경로:
  active name 수가 작을 때 equality register는 싸다.
  긴 자연문맥의 active relation 수가 작다는 증거와 GPU 병렬 이점은 없다.

generic 부분:
  equality, freshness, register, alpha-renaming, orbit-finite control.

GLIM 고유분:
  name payload의 무손실 bit 운반과 legal output뿐이며 predictive binding 이득은 미확인.
```

## 판정

`BLOCKED_REPEAT__EXPLICIT_ADDRESS_OR_FIXED_REGISTER`.

nominal 상태는 무한 어휘 형식에는 맞지만 raw GLIM에서 name/binder를 자생시키지 않는다.
주어진 binder를 쓰면 과거 명시주소 성공의 재표현이고, 스스로 찾으면 닫힌 address-discovery
문제로 돌아간다. 코드·학습·GPU를 열지 않는다.
