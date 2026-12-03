# GLIM4-P 연속탐색 Cycle 119 — 연결어미 이형태의 절경계·관계방향 감사

작성일: 2026-08-29  
판정: `NOVEL_SCOPE_GROUNDING__GENERAL_CONTENT_BINDING_STILL_BLOCKED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
목표:
  raw GLIM proper-part와 합법 실행을 유지하면서 동적 의미관계를 쓰고 선택 읽는
  GLIM 고유 일반 예측기관을 만든다.

이번 질문:
  조사 이형태가 아니라 -(으)면/-면, -(으)니/-니 같은 연결어미가
  raw address와 future-query 방향을 한 객체에서 함께 만들 수 있는가.

직접 판정값:
  자연 적용질량, nonlocal BPC, TRUE-SHUFFLE-TOKEN, 두-이력 구별,
  State/Write/Compose/Read/Credit/LegalOutput의 폐쇄성.
```

## 실패계보 비중복 검사

전체 `GLIM4_P*`, `GLIM4_02*` 문서에서 `-으면/면`, `-으니/니`, `연결어미`,
`connective ending`을 먼저 검색했다. 이 현상을 직접 후보로 감사한 기록은 없었다.

가장 가까운 계열은 다음 둘이다.

- Cycle105 AIA: 은/는·이/가·을/를 같은 조사 이형태에서 잠재 역할 `Z`를 만들었지만,
  어느 미래 술어에 붙는지 정하지 못했다.
- GAST: GLIM phase/jong 자체를 PUSH/POP으로 간주했으나 자연 control flow가 아니어서
  적용질량 `0.027%`, gain `-0.000016 BPC`로 봉인됐다.

연결어미의 차이는 표면 이형태가 선행절 끝에 놓이고 후행절과의 관계방향을 스스로 표시한다는
점이다. 따라서 `어느 술어를 먼저 고를 것인가`는 요구하지 않는다. GLIM 종성 자체를 임의
PUSH/POP으로 쓰지도 않는다. 이 범위접지는 기존 둘과 비동형이다.

## 자연 언어학 근거와 한계

- `-으면`은 연결어미이면서 양태요소로 진리조건 의미를 합성한다.
  https://kiss.kstudy.com/Detail/Ar?key=3819338
- `-(으)니` 연구는 세종 구문분석 말뭉치에서 1,045문장을 추출해 선·후행절의 의미관계를
  분석했다. https://journal.kci.go.kr/koreall/archive/articleView?artiId=ART001912051
- 한국어 연결어미 뒤에서 절 분절이 가능하다는 독립 공학 근거가 있다.
  https://aclanthology.org/anthology-files/pdf/paclic/2020.paclic-1.16.pdf
- 2,767만 어절 말뭉치 연구는 고빈도 연결어미 104개를 추출했다.
  https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003348538

이는 현상이 실재하고 희귀 예문 하나가 아님을 보이지만, coda-conditioned pair가 전체 legal
choice site의 `5%` 이상이라는 증거도, local 대비 `0.05 BPC`라는 증거도 아니다.

## 종이 메커니즘

```text
C : 선행 어간 마지막 GLIM 종성 proper-part
S : 관측 연결어미 surface
Z : C에 따라 S가 바뀌어도 동일한 connective law를 갖는 잠재 관계
o : 연결어미 occurrence 주소
q : 같은 raw 문장 안에서 o 뒤의 legal choice site
```

```text
State:
  closed (C,S)<->Z certificate bank + 현재 문장의 exact occurrence proof

Write:
  연결어미가 닫히면 (o,Z)를 쓰고 o를 선행절 종료·후행절 방향 경계로 표시

Compose:
  fixed certificate bank에서 address shift + raw boundary union + time-directed LFP

Read:
  o 뒤 legal q에 도달하는 Z certificate만 branch score에 사용

Credit:
  pair reconstruction + prequential next-choice NLL + rule/working-memory bits

LegalOutput:
  GLIM-C legal branch만 정규화
```

이 메커니즘은 Cycle105의 `scope 없음`을 고친다. 그러나 `Z`는 관계 종류와 방향만 나타내고
선행절 내용은 나타내지 않는다.

## 두-이력 충돌검정

같은 연결어미 `Z=조건`으로 끝나는 서로 다른 선행절 `A`, `B`를 잡는다.

```text
State(A + Z) = State(B + Z) = Z
```

이면 모든 같은 후행 prefix/query에서 Read 분포가 같아진다. 실제 다음 선택이 선행절 내용에
따라 달라지는 자리에서는 둘을 구별할 수 없다. 따라서 일반 예측기관은 최소한 `T(A) != T(B)`인
내용상태를 추가해야 한다.

가능한 추가는 기존 봉인 삼분기로 돌아간다.

```text
T(A)=exact raw clause     -> sentence/corpus ledger
T(A)=dense summary        -> vector/SSM/attention/fast-weight
T(A)=learned symbolic law -> term selector가 필요한 ILP/anti-unification/program search
```

연결어미는 term boundary와 relation direction을 새로 주므로 Cycle20의 missing term structure를
일부 줄인다. 하지만 어떤 선행절 둘을 같은 내용변수로 묶을지, 현재 query에 어떤 값을 대입할지는
여전히 만들지 못한다. GLIM 초중종 조립법에서 이 의미몫은 나오지 않는다.

## GLIM 소유권 감사

종성 proper-part는 `으니/니`, `으면/면`의 surface pair를 unseen stem에도 재사용하는 데 실제
leaf가 될 수 있다. 그러나 잠재 연결관계 `Z`를 찾은 뒤의 future law는 whole-token 쪽도 고정
decode 회로와 pair table로 모사할 수 있다. 가능한 이점은 유한자료 sample sharing이지 원리적
정보 우위가 아니다.

기존 AIA 1M에서 nonlocal TRUE-SHUFFLE은 `+0.0000207 BPC`이고 신뢰구간 하한은 음수였다.
연결어미만 다시 골라 같은 Z-only predictor를 돌리면 sealed ablation의 후보·suffix 재튜닝이다.
내용상태 연산이 새로 닫히기 전에는 실행하지 않는다.

## 근본·형식·공학 카드

```text
근본 구조:
  GLIM 종성 proper-part가 allomorph inverse proof에 실제 필요하고,
  연결어미 occurrence가 raw 절경계와 미래 관계방향을 함께 만든다.

형식 계약:
  fixed-Theta Compose, E/D left-inverse, time direction, two-history distinction,
  legal mass 1을 요구한다.

공학 경로:
  Z-only는 작은 rule bank지만 일반성이 없다. exact clause를 더하면 parameter는 작아도
  working ledger와 irregular query 비용이 커진다. 비용을 숨기지 않는다.

generic 부분:
  suffix induction, clause segmentation, Datalog proof, count/MDL credit.

GLIM 고유분:
  coda-conditioned surface pairing과 unseen-stem inverse 재사용뿐이다.

미확인:
  자연 적용질량/BPC 문턱, TOKEN 소유권, 선행절 내용의 무벡터 재사용 연산.
```

## 판정

```text
맞음:
  연결어미는 raw text에서 relation type, 선행절 종료, 후행절 방향을 한 occurrence로 접지한다.
  이는 case-particle AIA의 scope 병목을 실제로 줄이는 새 자연 seed다.

틀림:
  relation type과 boundary만으로 선행절 내용까지 보존·선택 읽기할 수 있다.
  연결어미 subset만 바꿔 Z-only 1M을 재실행하면 새 일반 알고리즘이 된다.

미확인:
  이 boundary seed 위에서 exact ledger나 vector 없이 내용몫과 query binding이 자생한다.
```

최종 상태는 `NOVEL_SCOPE_GROUNDING__GENERAL_CONTENT_BINDING_STILL_BLOCKED`다. 범위접지는 새
진척으로 보존하지만 `READY_FOR_APPROVAL` 후보는 아니며 코드·학습·GPU는 열지 않는다.
