# GLIM4-P 연속탐색 Cycle 263 — synchronization/tree code와 무상 ancestry certificate 경계

작성일: 2026-08-30  
판정: `NEW_NO_FREE_CERTIFICATE_BOUND__SYNCHRONIZATION_STRINGS_AND_TREE_CODES_RECOVER_AN_INDEX_ONLY_BECAUSE_THE_ENCODER_TRANSMITS_INDEX_OR_EDGE_LABEL_REDUNDANCY__CANONICAL_ONE_CODEWORD_GLIM_HAS_ZERO_CAPACITY_FOR_AN_INDEPENDENT_ANCESTRY_VARIABLE__POSITION_RECOVERY_IS_NOT_SEMANTIC_PARENT_RECOVERY__NO_READY_CANDIDATE`

~~~text
CODE = NOT_WRITTEN
DATA_DOWNLOAD = NOT_RUN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
~~~

## 활성 GOAL 카드

~~~text
활성 GOAL:
  GLIM 문자-비트 직접 치환과 legal execution/composition이 vector preprocessing으로 사라지지 않고,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 일반 predictor를 찾는다.

현재 미해결 병목:
  Hawkes는 type-level relation law를 학습하지만 개별 event parent는 nonzero-entropy latent variable이다.
  parent가 유일하지 않으면 genealogical occurrence address를 만들 수 없다.

후보가 병목을 바꾸는 직접 메커니즘:
  synchronization string 또는 tree code처럼 stream에 online certificate를 실어,
  event ancestry와 later query가 같은 address를 오류에도 복구하게 한다.

GOAL 진전을 판정할 직접 측정값:
  ordinary canonical GLIM corpus를 바꾸거나 symbol을 추가하지 않은 상태에서
  surface history로 결정되지 않는 ancestry variable을 zero-error 복구하는가.

성공 시 달라지는 것:
  latent parent inference 없이 Write 때 persistent label을 만들고 Read 때 같은 label을 재생성한다.

우회하지 않았다는 근거:
  insdel 복구율 자체를 성과로 세지 않고, semantic occurrence route와 GLIM ownership만 판정한다.
~~~

## 문헌의 실제 양성

### synchronization string

Haeupler와 Shahrasbi의 synchronization string은 insertion/deletion으로 위치가 어긋난 symbol에
위치 index를 다시 붙이는 coding primitive다. 길이 `n`의 payload `x_1,...,x_n`에 별도 index string
`s_1,...,s_n`을 사용하고 수신 symbol에서 원래 위치를 추정한다.

~~~text
payload alphabet:       Sigma_x
index alphabet:         Sigma_s, |Sigma_s| = epsilon^(-O(1))
transmitted symbol:     (x_i, s_i) in Sigma_x x Sigma_s
~~~

원 논문은 이 indexing으로 insdel error를 substitution/erasure 계열로 바꾸며, ECC를 약간 더 큰
alphabet의 insdel code로 변환한다. survey도 message symbol의 일부를 synchronization index에
명시적으로 배정한다고 설명한다. 즉 index는 noisy payload에서 저절로 발견된 semantic label이 아니라
encoder와 decoder가 공유하는 추가 coding information이다.

이 primitive의 정확한 양성은 다음이다.

> known index sequence를 함께 전송하면 constant alphabet과 online/local decoding으로
> insertion/deletion 뒤의 **물리적 symbol position**을 강건하게 복구할 수 있다.

### tree code

tree code는 입력 prefix가 지나간 rooted tree의 각 edge에 output alphabet symbol을 붙인다. 입력 bitstring의
각 prefix는 root-to-node path이고, encoder는 그 path의 edge labels를 online으로 출력한다. 서로 처음 갈라진
두 입력 prefix의 output suffix가 일정 비율 이상 다르게 되도록 distance를 보장한다.

binary input에 output alphabet `Sigma`를 쓰는 표준 정의의 rate는

~~~text
rate = 1 / log2(|Sigma|)
~~~

이다. constant distance를 얻는 tree code는 message prefix와 별개의 edge-label codeword를 출력한다.
따라서 이 역시 `관계를 관측에서 발명`하는 원리가 아니라, encoder가 이미 아는 message/path에
causal redundancy를 붙여 noisy channel에서 복구하는 원리다.

### 보존할 성공원리

두 계열에서 GLIM 연구에 실제로 쓸 수 있는 원리는 다음뿐이다.

~~~text
1. causal prefix마다 지속 label을 부여할 수 있다.
2. label 간 distance를 강제하면 noise 뒤에도 route를 복구할 수 있다.
3. online encoding과 local/streaming decoding이 가능하다.
4. 이 보증에는 encoder가 먼저 아는 path와 전송되는 certificate redundancy가 필요하다.
~~~

이는 `relation address가 이미 있을 때 안전하게 운반`하는 양성이다. address의 의미나 parent를 발명하지 않는다.

## canonical GLIM의 무상 certificate 불가능성

ordinary surface history를 `X`, canonical GLIM bitstream을 `B=phi(X)`, 필요한 semantic ancestry를 `A`라 하자.
canonical GLIM은 각 surface sequence에 하나의 prefix-free code stream을 주며 lossless decode된다.

~~~text
B = phi(X)
X = phi_inverse(B)
~~~

추가 symbol, alternate spelling, side channel 없이 `B`에 certificate가 이미 있다고 주장하면 그 certificate
`C`는 `B`, 따라서 `X`의 결정함수다.

~~~text
C = f(B) = f(phi(X))
H(C | X) = 0
~~~

그러나 Cycle262의 Hawkes 반례처럼 같은 observed `X`에 parent 후보가 둘 이상 남으면

~~~text
H(A | X) > 0
~~~

이다. 이때 `C=f(X)`만으로 `A`를 zero-error 복구할 수 없다. 더 강하게, fixed surface `x`에 canonical
codeword `phi(x)`가 하나뿐이면 encoder `E(x,a)`가 서로 다른 `a`를 같은 legal GLIM 출력 안에서 구별할
방법이 없다.

~~~text
for a1 != a2 with the same x:
  E(x,a1) = phi(x) = E(x,a2)

therefore:
  decoder cannot recover a from canonical GLIM alone
~~~

ancestry를 exact 복구하려면 다음 중 하나를 반드시 지불한다.

~~~text
1. extra alphabet/symbol/bit 또는 alternate codeword:
   평균 최소 H(A | X)만큼 side information이 필요.

2. surface X 자체를 수정:
   ordinary corpus와 language-model target을 바꾸며 원문 보존 계약 위반.

3. A를 X의 결정함수로 제한:
   position, literal content, local grammar route로 환원.

4. 모든 가능한 A를 보존:
   Cycle262의 growing genealogy hypothesis ledger로 환원.
~~~

이는 GLIM만의 불가능성이 아니라 unique lossless code에 독립 변수를 공짜로 추가할 수 없다는 정보 경계다.

## forced bit·choice bit·variable length는 여분 channel이 아니다

GLIM-C의 forced transition은 legal prefix가 주어지면 다음 bit가 하나뿐이다.

~~~text
H(forced_bit | legal_prefix) = 0
~~~

따라서 forced bit를 ancestry mark로 읽어도 surface GLIM program이 이미 가진 정보 이상을 만들지 않는다.
다른 forced bit를 고르면 illegal program이 된다.

choice bit는 합법 문자 identity를 결정한다. ancestry에 따라 choice를 바꾸면 다른 문자를 출력하므로
원문을 보존하지 않는다. variable codeword length도 문자에 의해 결정되고, matched TOKEN/SHUFFLE이 같은
length/codeword multiset을 가지므로 별도 GLIM-owned index capacity가 아니다.

prefix-free grammar가 주는 것은 정확한 character boundary와 legal state다. 이는 bit 위치를 복구하지만
`이 query가 어느 과거 semantic occurrence를 가리키는가`는 복구하지 않는다.

~~~text
GLIM-C certificate:
  current legal program state / character boundary / C-J-T component provenance

missing certificate:
  source occurrence identity / semantic parent / later-query same-row reference
~~~

## synchronization과 ancestry의 대상 불일치

synchronization index `s_i`가 복구하는 답은 `이 symbol이 원래 몇 번째였는가`다. semantic query가 필요한 답은
`현재 표현이 어느 과거 occurrence의 value를 요구하는가`다.

position `i`를 exact address로 쓸 수는 있다. 그러나 later query가 `i`를 운반하지 않으면 Read는 여전히
모든 과거 row에서 target position을 찾아야 한다. query에 `i`를 함께 넣으면 supplied pointer다.

~~~text
robust position recovery != semantic reference discovery
~~~

tree code도 encoder가 입력 path를 이미 알고 있을 때 그 path를 강건하게 구별한다. Hawkes parent처럼 encoder
자신도 관측 prefix만으로 알 수 없는 latent ancestry에는 어떤 edge를 골라야 할지 먼저 정해지지 않는다.

## 종이 후보 — GLIM Ancestry-Certified Tree Stream

~~~text
이름:
  GACTS (GLIM Ancestry-Certified Tree Stream)

State:
  GLIM-C legal state
  + synchronization/tree-code encoder state
  + certificate-to-event posting ledger.

Write(address,value):
  parent address가 이미 알려지면 tree edge label을 출력하고 posting에 value를 쓴다.
  raw GLIM prefix에서 parent가 uncertain하면 어떤 edge/path를 써야 할지 정해지지 않는다.

Compose(S_A,S_B):
  fixed index string이나 known message path는 online concatenate/continue할 수 있다.
  B의 event가 A의 어느 occurrence child인지 unknown이면 cross-boundary ancestry를 합성하지 못한다.

Read(query,state):
  query가 같은 certificate를 명시하면 direct posting Read가 가능하다.
  ordinary query에는 certificate가 없으며 position label은 semantic target을 정하지 않는다.

Credit:
  code distance/decoding error는 label 운반을 학습할 수 있다.
  natural next-choice NLL은 ambiguous parent 중 어느 ancestry label을 보낼지 감독하지 않는다.

LegalOutput:
  side-channel certificate를 GLIM 출력과 분리하면 surface GLIM은 exact normalize 가능하다.
  certificate까지 GLIM choice에 넣으면 surface 문자가 바뀌거나 alphabet이 확장된다.
~~~

GACTS는 address transport로는 작동하지만 address birth와 semantic Read를 해결하지 않는다.

## Compose 반례

같은 surface stream `X`와 exact canonical bitstream `B`를 가진 두 latent histories를 생각한다.

~~~text
world 1: parent(event_i) = event_j
world 2: parent(event_i) = event_k
j != k
P(world 1 | X) > 0
P(world 2 | X) > 0
~~~

GLIM-only state가 `S(B)`라면 두 world의 state는 같다. 그러나 correct genealogical address와 later direct Read는
달라야 한다. 따라서 `S(B)`는 두 world를 동시에 정확히 나타낼 수 없다.

별도 tree label을 붙이면 두 state를 구별할 수 있지만, 그 label을 고르는 oracle이 parent 정보를 이미 공급한
것이다. 모든 label path를 남기면 hypothesis ledger가 성장한다.

## 과거 실패사 환원 감사

| 가까운 계열 | 같은 부분 | 이번에 새로 확정한 경계 | 판정 |
|---|---|---|---|
| Cycle51 content-synchronized landmark | raw content에서 stable boundary | synchronization **code**는 noise-robust index지만 extra index alphabet을 지불 | boundary는 보존, semantic route 아님 |
| Cycle40 address birth 삼분법 | position/content/predictive latent | coding redundancy는 네 번째 무상 address source가 아님 | supplied side channel |
| Cycle116 fixed-code simulation | fixed GLIM code는 TOKEN이 상수비용 모사 | tree/sync label을 GLIM에 고정 삽입해도 generic code overhead | GLIM ownership 없음 |
| Cycle217 two-sided anchor | source/query 양쪽 same route 필요 | one-sided position code는 query semantic match를 만들지 않음 | Read 실패 |
| Cycle224 redundant witness | 중복 표지가 finite feature를 복구 | artificial code redundancy와 natural relation witness를 분리 | arbitrary occurrence 불가 |
| Cycle225 list route | side information으로 candidate 축소 | sync code도 supplied index가 있어야 decode | pair birth 없음 |
| Cycle262 Hawkes genealogy | uncertain parent와 growing hypotheses | coding은 known label transport이지 latent parent inference가 아님 | parent entropy 유지 |

따라서 sync/tree code를 GLIM bit 배치, code distance, alphabet 크기만 바꿔 구현하는 것은 F3/F4/F7/F8 반복이다.

## 근본·형식·공학 카드

~~~text
근본 구조:
  canonical GLIM의 prefix-free legal execution, forced choice, C/J/T provenance를 그대로 사용한다.
  이 구조는 surface/boundary certificate는 주지만 independent semantic ancestry channel은 주지 않는다.

형식 계약:
  phi는 surface sequence의 unique lossless code다.
  H(A|X)>0인 ancestry를 같은 phi(X)에서 zero-error decode할 수 없다.
  extra certificate를 붙이면 code alphabet/language와 state contract가 바뀐다.

공학 경로:
  sync string은 index symbol당 log2(|Sigma_s|) bits와 decoder를 지불한다.
  tree code는 rate 1/log2(|Sigma|)의 causal redundancy를 지불한다.
  direct value Read에는 certificate-to-row posting도 필요하다.
  이 비용은 parameter 밖 side information/ledger로 숨기지 않는다.

generic 부분:
  error-correcting code, online edge labeling, robust position index, posting lookup.

GLIM 고유분:
  legal boundary와 forced-path verification. semantic ancestry에서는 TRUE만의 여분 capacity가 없다.

미확인 주장:
  ordinary natural GLIM surface 자체가 artificial code를 추가하지 않고 high-mass semantic ancestry를
  two-sided로 명시한다는 주장. 현재 증거 없음.
~~~

## matched TRUE/SHUFFLE/TOKEN 판정

세 arm에 같은 sync alphabet, tree-code distance, transmitted certificate bits, posting rows, decoder work를 주면
position recovery는 동일하게 가능하다.

~~~text
TRUE:
  canonical GLIM stream + certificate budget R

SHUFFLE:
  matched legal shuffled code stream + same R

TOKEN:
  token stream + same R
~~~

certificate가 semantic parent를 oracle로 받으면 세 arm 모두 성공한다. oracle을 제거하면 세 arm 모두 ancestry를
모른다. GLIM forced/length 구조가 R을 0으로 만드는 경로는 unique-code theorem에 막힌다.

## 최종 판정

~~~text
State       = ROBUST_POSITION_CODE_PASS / SEMANTIC_ANCESTRY_FAIL
Write       = CONDITIONAL_PASS_ONLY_IF_PARENT_LABEL_IS_ALREADY_KNOWN
Compose     = CODE_STREAM_PASS / LATENT_CROSS_BOUNDARY_PARENT_FAIL
Read        = PASS_ONLY_WITH_SUPPLIED_QUERY_CERTIFICATE
Credit      = CHANNEL_ERROR_PASS / SEMANTIC_PARENT_CREDIT_FAIL
LegalOutput = SURFACE_ONLY_PASS / EMBEDDED_CERTIFICATE_VIOLATES_CANONICAL_LANGUAGE

F1-F14 repetition = NO_NEW_RUN
additional certificate capacity in canonical GLIM = 0 for A not determined by X
natural nonlocal two-sided certificate mass = NOT_ESTABLISHED
READY_FOR_APPROVAL = NO
~~~

판정은 다음과 같다.

~~~text
NEW_NO_FREE_CERTIFICATE_BOUND__SYNCHRONIZATION_STRINGS_AND_TREE_CODES_RECOVER_AN_INDEX_ONLY_BECAUSE_THE_ENCODER_TRANSMITS_INDEX_OR_EDGE_LABEL_REDUNDANCY__CANONICAL_ONE_CODEWORD_GLIM_HAS_ZERO_CAPACITY_FOR_AN_INDEPENDENT_ANCESTRY_VARIABLE__POSITION_RECOVERY_IS_NOT_SEMANTIC_PARENT_RECOVERY__NO_READY_CANDIDATE
~~~

sync/tree code의 causal redundancy와 local decoding은 **이미 존재하는 route의 강건한 운반기**로만 보존한다.
GLIM occurrence address의 탄생기관으로는 닫는다. 코드·학습·CPU·GPU를 열지 않는다.

## 다음 비동형 감사

artificial certificate channel은 닫혔다. 다음에는 corpus를 바꾸지 않고 자연 stream 자체에 이미 나타나는
**compositional distinguishing description**이 occurrence를 유일하게 지칭하는지 감사한다.

~~~text
다음 질문:
  proper name 하나나 exact literal equality가 아니라,
  여러 raw observed relation의 짧은 conjunction이 active rows 중 하나만 구별하고
  later query에서도 같은 description을 causal하게 재생성할 수 있는가.

필수 통과조건:
  1. description은 target 이전 raw surface 양쪽에서 계산된다.
  2. 같은 type의 둘 이상 occurrence를 실제로 구별한다.
  3. full literal/position ID, supplied parser, vector similarity로 환원되지 않는다.
  4. description law + graph/ledger + query 총비용을 센다.
  5. TRUE proper-part가 matched TOKEN/SHUFFLE보다 description을 더 짧게 만든다.
~~~

이는 extra code를 삽입하는 문제가 아니라 natural referential content의 zero-error/list-identification 조건 문제다.
Cycle84~86 RAPI의 임의 predicate search를 재실행하지 않고, 먼저 distinguishing-description theorem과 raw text의
관측 전제가 실제로 맞는지만 감사한다.

## 1차 출처

- Haeupler and Shahrasbi, *Synchronization Strings: Codes for Insertions and Deletions Approaching the Singleton Bound*: https://arxiv.org/abs/1704.00807
- Haeupler and Shahrasbi, *Synchronization Strings and Codes for Insertions and Deletions — a Survey*: https://arxiv.org/abs/2101.00711
- Cheng, Li and Wu, *Synchronization Strings: Efficient and Fast Deterministic Constructions over Small Alphabets*: https://arxiv.org/abs/1710.07356
- Cohen, Haeupler and Schulman, *Explicit Binary Tree Codes with Polylogarithmic Size Alphabet*: https://doi.org/10.1145/3188745.3188928

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE40_ADDRESS_BIRTH_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE51_CONTENT_SYNCHRONIZED_LANDMARK_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE84_RAPI_CERTIFIED_CREDIT_SYNTHESIS_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE86_NATURAL_CERTIFICATE_OWNERSHIP_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE116_FIXED_CODE_SIMULATION_LEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE217_TWO_SIDED_ANCHOR_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE224_NATURAL_REDUNDANT_RELATION_WITNESS_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE262_HAWKES_GENEALOGY_PARENT_ENTROPY_BOUND_2026-08-30.md`
