# GLIM4-P 연속탐색 Cycle 248 — 순서·병렬 대응 route 감사

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__ORDINAL_ZIP_PRESERVES_A_SUPPLIED_ROUTE_BUT_DOES_NOT_PREDICT_NEW_CONTENT`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
목표:
  GLIM 문자-비트와 합법 실행·조립을 끝까지 보존하면서 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 predictor를 만든다.

이번 질문:
  “A와 B는 각각 X와 Y”의 순서 대응이 arbitrary content를 묶는 자연 two-sided
  relation이고, GLIM learner + ledger의 새 Gather route가 될 수 있는가.
```

## 문헌에서 확인된 실제 구조

Gawron과 Kehler의 respective-reading 분석에서 conjoined phrase의 원소는 언급 순서에 따라 pairwise
대응할 수 있다. 이는 finite 성·수·격 feature가 아니라 서로 다른 arbitrary constituent를 ordinal로
묶는다는 점에서 Cycle224의 agreement보다 강하다. 그러나 exact sequencing function은 문맥이 정하며,
해당 reading은 `respectively`가 없어도 생길 수 있다. 즉 표지 하나가 완전한 instance route를 주는
단순 문법은 아니다.

한국어 `각각`도 논문에서는 distributive operator 또는 relational modifier로 분석된다. 복수 NP·종류·사건에
대한 배분, scope, right-node-raising과의 결합이 모두 존재하므로 `각각 = 두 목록의 동일 ordinal exact zip`
으로 고정할 수 없다. 표면 marker는 후보 construction을 열지만 list boundary·arity·scope·pairing을 전부
결정하지 않는다.

## 가장 강한 형식

두 목록이 이미 올바르게 parse됐다고 가정하면 다음 장부는 정확하다.

```text
State:
  active construction instances K
  source list K.src[1..m]
  value list  K.val[1..m]

Write:
  list item을 관측할 때 row (K, side, ordinal) -> arbitrary content를 기록

Compose:
  같은 K 안에서 source/value ordinal을 보존하고 block boundary를 넘을 때
  미완성 list와 instance identity를 재생해야 함

Read:
  route=(K,i)가 주어지면 K.src[i] 또는 K.val[i]를 O(1)에 Gather

Credit:
  next legal-choice NLL + K/boundary/ordinal/index bits + content exception bits

LegalOutput:
  GLIM-C가 합법 bit branch와 문자 조립을 보장
```

이 구조는 **route가 주어진 뒤** arbitrary content와 ordinal scaffold를 분리해 충돌을 줄인다. Cycle216의
stimulus-invariant index code와 같은 성공원리이며, 순서·boundary를 보존하는 장부 모듈로는 유효하다.

## 예측 시점 반례

`A와 B는 각각 X와 Y다`에서 X와 Y가 처음 등장한다면, A·B와 `각각`만 보고 X·Y의 bit를 예측할
정보는 없다. ordinal zip은 X를 본 뒤 `X는 A의 값`이라고 해석하거나 저장할 수 있지만, X 자체를
사전에 생성하지 못한다.

X·Y가 앞 문맥에 이미 있었다면 값을 찾는 데 다음 중 하나가 추가로 필요하다.

```text
exact A/B identity key
parsed property/relation key
recent compatible construction K
learned semantic similarity/query
```

첫째는 literal/entity ledger, 둘째와 셋째는 supplied parse·schema·recency route, 넷째는 vector/latent
router다. ordinal은 이미 선택된 construction 안의 `i`만 주고, Cycle237이 요구한 active instance `K`의
route evidence를 만들지 않는다.

## GLIM3 116E와의 구분

이 제안은 봉인된 `K8_ORDERED_RELATION_BINDING_FAIL`과 동일한 실험은 아니다.

```text
116E:
  predicate마다 ROTL(subject) XOR object 관계원형을 학습해 미본 반대 참여자를 합성

이번 ordinal zip:
  표면 construction에서 이미 주어진 list ordinal을 exact ledger address로 보존
```

따라서 116E 실패를 재실험하진 않는다. 반대로 ordinal zip은 관계원형을 학습하지 않으므로 116E가
실패한 일반 S-O binding을 해결했다는 증거도 아니다.

## 근본·형식·공학 카드

```text
근본 구조:
  GLIM proper-part로 와/과, 은/는 같은 allomorph와 합법 경계를 공유 표현할 수 있다.

형식 계약:
  exact Read의 실제 주소는 (construction instance K, ordinal i)다.
  i만 보존하면 여러 active list가 충돌한다.

공학 양성:
  K가 열린 뒤 packed ordinal tape와 succinct row index로 O(1) Gather가 가능하다.

generic 부분:
  list parsing, construction instance tracking, ordinal addressing, respectively semantics.

GLIM 고유분:
  marker/allomorph를 작은 Boolean law로 실행하고 legal output을 조립하는 부분.
  nonlocal relation selection ownership은 아직 없다.

미확인:
  natural next-bit mass와 matched TOKEN 대비 추가 BPC·total-bit 이득.
```

## 제4 양성 관문 대입

| 조건 | 판정 | 이유 |
|---|---|---|
| two-sided observable | 부분 통과 | parse된 두 list와 marker 안에서는 가능 |
| arbitrary content binding | 통과 | ordinal row의 payload는 임의 span 가능 |
| predictive elimination | 실패 | 처음 나오는 payload를 ordinal만으로 예측 못 함 |
| bounded Gather | 조건부 통과 | `(K,i)`가 supplied일 때만 O(1) |
| natural mass `>=5%` | 미확인 | 각각/전자·후자류만으로는 근거 없음 |
| GLIM ownership `>=0.03 BPC` | 미확인 | marker와 ordinal은 TOKEN도 그대로 관측 |
| smaller total bits | 미확인 | K/boundary/parser 비용을 포함해야 함 |

## 판정

```text
맞음:
  순서 대응은 arbitrary content를 보존하는 실제 discrete relation이다.
  GLIM learner와 장부를 분리할 때 ordinal tape는 유효한 보조 장부다.

틀림:
  각각 marker나 순서만으로 아직 보지 않은 X·Y를 예측할 수 있다.
  ordinal i가 여러 active construction 중 instance K까지 자동 선택한다.
  marker allomorph 압축을 일반 의미 route 탄생으로 세는 주장.

미확인:
  explicit ordinal discourse pointer가 exact suffix/local predictor 위에서 충분한 자연질량과
  matched GLIM ownership을 내는가.
```

따라서 ordinal zip은 **새 일반 예측 알고리즘이 아니라 supplied-route 장부 최적화**로 보존한다.
코드·학습·CPU/GPU는 열지 않는다. 다음 탐색은 이미 확인된 output/literal/local 양성을 단순 합산하지
않으면서, payload가 나타나기 전에 query가 candidate content를 실제로 제거하는 natural operation에 한정한다.

## 1차 출처

- Gawron & Kehler, *The Semantics of Respective Readings, Conjunction, and Filler-Gap Dependencies*:
  https://doi.org/10.1023/B:LING.0000016452.63443.3d
- Kehler publication record and SALT respective-reading paper:
  https://akehler.github.io/publications/
- Oh, *A Compositional Semantic Analysis of Multiple Distributivity Marker Constructions*:
  https://scholarworks.gnu.ac.kr/handle/sw.gnu/27793
- Lee, Korean RNR dissertation (`kakkak` as a relational modifier):
  https://www.ideals.illinois.edu/items/14775

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE94_TIER_IDENTITY_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE208_EXACT_SELF_CUE_SUCCESS_CAUSE_REAUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE216_RETENTION_WRITE_SEPARATION_AND_SUPPLIED_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE227_NATURAL_CONTENT_IDENTITY_WITNESS_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE237_INSTANCE_ROUTE_INFORMATION_BOUND_2026-08-30.md`
- `GLIM3_116E_K8_순서관계글몸_결과판정.md` (evidence index의 git-deleted snapshot)
