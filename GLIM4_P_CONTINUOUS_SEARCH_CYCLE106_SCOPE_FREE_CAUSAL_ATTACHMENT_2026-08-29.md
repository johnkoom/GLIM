# GLIM4-P 연속탐색 Cycle 106 — 술어를 먼저 고르지 않는 인과 scope

작성일: 2026-08-29  
대상: `GLIM4-P/AIA-RAPI`  
상태: `PARSER_FREE_CAUSAL_SCOPE_DERIVED__CONTENT_QUOTIENT_PENDING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 문제의 재정의

Cycle 74·118A·119·120은 조사표지 명사구를 어느 술어에 붙일지 먼저 결정한 뒤 사건행을
썼다. 가장 가까운 술어, first predicate to the right, topic carry, role-direction purity가 모두
이 순서를 따랐고 clause ownership에서 실패했다.

그러나 GLIM-P의 직접 목표는 사람의 dependency tree 복원이 아니라 raw legal next-choice
예측이다. 따라서 governor를 먼저 정답처럼 확정할 이유가 없다.

```text
과거: role occurrence -> governor 선택 -> event row -> prediction
신규: role occurrence -> 모든 미래 legal site에 후보 proof -> predictive credit로 유효 proof만 존속
```

scope를 parse label이 아니라 **예측에 실제로 도달하는 시간방향 proof relation**으로 정의한다.

## State와 Write

Cycle 105가 발견한 잠재 이형태 기능기호를 `Z`라 한다.

```text
Theta : 승격된 closed AIA-RAPI certificate들의 공유 rule bank
A_t   : 현재 raw 문장경계 안의 exact occurrence/proof 작업장부
g_t   : GLIM-C legal state

Role_Z(x,o) : exact stem occurrence x가 시간주소 o에서 latent marker Z를 가짐
Site(q,b)   : q의 legal branch b
Before(o,q), RawBoundary(...), HasPart(...), Choice(...)
```

표지가 닫히면 `Role_Z(x,o)`만 쓴다. 아직 `SubjectOf(x,v)`나 `ObjectOf(x,v)`는 쓰지 않는다.
공백·문장부호·GLIM-C choice 이외의 parser boundary는 공급하지 않는다.

## scope 후보와 closed certificate

각 `Role_Z(x,o)` 뒤, 다음 raw 문장경계 전의 legal site `q`에 대해 RAPI search는 다음 꼴의
부분 certificate를 만들 수 있다.

```text
E: raw coda/suffix proof -> Role_Z(x,o)
D: Role_Z(x,o), C(o) -> observed surface allomorph
H: Role_Z(x,o) & Before(o,q) & topology_r(o,q) & optional context
   -> NextChoice(q,b)
```

`topology_r`는 raw boundary 수, 순서, GLIM proper-part 조건으로만 구성한다. 특정 한국어
조사명·품사·술어목록은 없다.

certificate는 다음을 전부 통과해야 승격된다.

```text
1. E/D left-inverse와 coda intervention
2. q가 o보다 미래이고 문장 raw boundary를 넘지 않음
3. x, Z, topology argument 각각을 제거/교환하면 proof 또는 branch score가 변함
4. 둘 이상의 문서와 prequential holdout에서 next-choice NLL 감소
5. MDL + rule bytes + 작업장부 bytes 포함 순이득
6. TRUE가 동일 search의 SHUFFLE/TOKEN보다 유리
```

어떤 명사구가 종속절 술어와 주절 술어 모두 앞에 있더라도 두 q가 모두 후보가 된다. 실제로
일반화되는 q 관계만 남는다. 유일한 인간식 parse를 강제하지 않으므로 attachment ambiguity가
곧바로 Write 오류가 되지 않는다.

## Compose와 Read

고정된 `Theta`에서 문장 조각을 이어 붙이면 occurrence address를 shift하고 raw boundary fact를
추가한 뒤 Datalog least fixed point를 취한다.

```text
Compose(A,B) = LFP_Theta(A union Shift(B) union RawBoundary(A,B))
```

exact proof deduplication, time direction, monotone clauses를 유지하면 node renaming을 제외하고
결합적이다. 학습 중 Theta 변경은 Compose 밖이다.

Read는 인간식 "이 명사의 술어가 무엇인가" query를 만들지 않는다.

```text
P(b | S_q) proportional to
  base_GLIM_score(g_q,b) + sum_{pi proves NextChoice(q,b)} weight(pi)
```

따라서 scope의 존재조건 자체가 legal prediction에 도달하는지로 닫힌다.

## 왜 role-stack/parse forest의 반복이 아닌가

```text
role-stack:
  한 attachment를 먼저 선택하고 그 선택을 상태로 보존한다.

parse forest:
  완전 parse 후보들과 정규화된 parse 확률을 보존한다.

이번 상태:
  parse object가 없고, raw occurrence에서 legal branch까지 닫힌 소수의 shared causal proof만
  보존한다. 서로 양립 불가능한 인간 parse가 같은 예측을 만들면 구별하지 않는다.
```

즉 parsing의 대체물이 아니라 predictive sufficient relation을 직접 찾는다. 다만 q마다 exact
행을 영구 저장하면 다시 ledger이므로 승격 후에는 shared certificate만 Theta에 남고 `A_t`는
raw 문장경계에서 만료한다. 장거리 담화기억은 별도 증거가 나오기 전 추가하지 않는다.

## 탐색·공학 경계

모든 `(o,q)`를 명시적으로 만들면 문장길이 제곱의 작업량이다. Cycle 85의 admissible bound를
그대로 적용한다.

```text
support < 5%                      -> descendant prune
upper possible BPC gain < 0.05    -> descendant prune
document support < 2              -> descendant prune
closed bundle의 MDL net gain <= 0 -> delete
```

동일 Z의 active occurrence는 identity가 필요 없는 1차 syntax proof에서는 count/earliest/latest로
합칠 수 있다. 하지만 entity x가 필요한 relation에서는 exact occurrence를 유지하고 비용을
숨기지 않는다.

```text
보고비용 = |Theta| + persistent training index + peak |A_t| + query latency
```

natural 1M에서 visited grounding 수가 실제로 작아지는지는 아직 미확인이다.

## 문헌 대조

일본어 case-frame 연구는 case marker와 sentence-final verb의 유용성을 이용해 raw corpus에서
case frame을 만들었다. 하지만 실제로는 KNP parser로 reliable modifier-head relation을 먼저
추출하고, verb-closest-case pair 뒤 thesaurus clustering을 썼다.

- https://aclanthology.org/H01-1043/
- https://aclanthology.org/C00-1063/

unsupervised semantic-role induction도 보통 argument identification, dependency label, verb lemma를
관측으로 준다. 따라서 이들을 raw-text 해결의 증거로 확대하지 않는다.

- https://aclanthology.org/W12-3404/

이번 합성은 parser가 주던 attachment를 제거하고 raw next-choice proof reachability로 바꾼다.

## 남은 내용 의미 문제

`Role_Z`만으로는 "목적격 같은 표지가 있다"는 구조를 알 뿐, x와 미래 술어 내용의 유사성은
일반화하지 못한다.

```text
H가 exact x 또는 exact q surface를 조건으로 삼음 -> corpus ledger / TOKEN family
H가 x를 무시함                         -> identity 없는 Petri count family
H가 외부 embedding/thesaurus를 씀      -> vector/external schema
```

다음 단계는 AIA가 자생시킨 Z-labeled relation graph에서 entity와 predicate를 **이산 관계몫**으로
동시에 묶되, Cycle 18/30/80의 raw context quotient나 fixed-edge color refinement와 다른지를
증명하는 것이다. 핵심 차이는 이번에는 edge type Z 자체가 raw GLIM invariant에서 태어났다는
점이지만, 이 차이가 충분한지는 아직 판정하지 않았다.

## 여섯 메커니즘

| 항목 | 판정 |
|---|---|
| State | shared closed certificates + sentence-local occurrence proof ledger |
| Write | 역할표지만 쓰고 governor/event row는 선결하지 않음 |
| Compose | fixed-Theta time-directed LFP |
| Read | 모든 legal q branch의 proof mass |
| Credit | attachment 대신 certificate 단위 prequential NLL/MDL intervention |
| LegalOutput | GLIM-C legal normalization |
| 비동형성 | parse 선택이 아니라 raw role occurrence-to-choice causal reachability |

## 판정

```text
맞음:
  술어 attachment를 먼저 맞히지 않고도 scope를 next-choice causal proof로 정의할 수 있다.
  이는 first-right/stack/parse-forest와 다른 State/Write 순서다.

틀림:
  role marker의 존재만으로 lexical content meaning까지 생긴다.
  후보 proof를 전부 보존해도 큰 장부 문제가 사라진다.

미확인:
  AIA가 만든 role edge에서 entity/predicate 관계몫이 GLIM-owned하게 자생한다.
  자연 1M에서 search와 grounding이 실용적이고 nonlocal margin을 넘는다.
```

현재 상태는
`PARSER_FREE_CAUSAL_SCOPE_DERIVED__CONTENT_QUOTIENT_PENDING`.

