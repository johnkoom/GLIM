# B104 후보 — 강한 호출표를 기준으로 문맥 잔여가 남는가

상태: 실행 전 계약, 코드 준비·실행/새점수0. B103은 조립 선택효과 SELECT_ONLY−GLOBAL+13.205bit를 확인했지만 FIXED/ADDITIVE 관문 미달이었다. 같은 DIAG 노브 반복이나 품질 기준 변경 대신, 다음 실제 모델변경을 판별하는 FIT 원인 분해다.

LM 장점: canonical 부품 관계를 여러 어절에서 공유해 필요한 조립을 선택하는 이득이, 전역 조립 호출표를 더 잘 외운 효과를 넘어서는가. 단계②의 강한 전역선호와 문맥 Read/Credit을 구별한다. FIXED는 조립2072호출 각각의 전역 선호를 가진2082계수이며 JOINT 기준SHARED63과 gate/COPY도 다르다. 비교 차이를 곧바로 문맥 부족이나 호출 부족으로 단정하지 않는다.

입력: 불변 B99 FIXED/SHARED, B102 JOINT/PAIR/ADDITIVE/SHUFFLE 동결계수 및 검산, B96 BANK의 고정 FIT13문서4718행20694기호, B98 LODO FIT R와 원래D, B100 causal 필드 feature. 원문/문법/입력/모델/λ/seed/coef/부모 변경 및 새optimizer/fit0. 기존DIAG 재채점/재학습0, 분석은 FIT한정이다.

읽기1: 모든 후보 분포의 NONE/COPY 및 GEN 가족질량을 B99 FIXED로 고정한다. valid GEN 총량도 각행 FIXED로 맞추고, valid/invalid 집합 안의 상대선택만 각 동결 FIXED/SHARED/JOINT/PAIR/ADDITIVE/SHUFFLE에서 가져온다. invalid는 같은R fallback, 같은출력hit의 모든latent 질량은 합산한다. 빈 집합은0, 모든 분포합1 및 zero효과를 확인한다. 전FIT 원문손실/생성지원층/다른층/문서별 차이를 전부 저장한다. in-sample gain은 다음설계 진단이지 자연전이 성공이 아니다.

읽기2: FIXED의 matched choice를 기준으로 원래0잔차에서 후보 상대선택의 원문 손실 미분을 계산한다. 각행 valid정규화q_i, 관측GEN targetposterior pG, 각latent GEN hitposterior p_i를 쓰면 g_i=q_i*pG−p_i다. invalid후보는0, 각행합0. 이를 제공된operator/source위치/donor위치2072호출 및 초중종joint125상태(미활성별도)별·FIT문서별로 합산한다. 학습이나 새계수선택을 하지 않는다.

판별: 같은 호출 안에 서로 다른 제3 문맥 상태에서 올려야/낮춰야 하는 방향이 반복되는지 원시 표를 전부 보존한다. 같은source/donor pairmask를 가진 상태끼리 비교해 제3문맥이 달라진 대비를 별도 표시한다. 각방향에 적어도3개FIT문서의 같은부호 지지가 있는 경우를 반복지원으로 명시하고 모든부족/상충/미활성도 함께 보고한다. 문서들은 모두FIT이므로 독립일반화가 아니다. 이 sign진단은 모든 관계학습의 보편필요조건이나 성공률이 아니며 해당가설의 설계근거다. joint sign변화만으로 ADDITIVE보다 공동상호작용이 필요하다고 하지 않는다.

다음행동을 고정한다. matched 선택 양성이 있고 문맥상태의 반복지원도 남으면 강한 FIXED 전역선호 위의 문맥 잔차 학습을 설계한다. matched 차이가 사라지고 차이가 gate/COPY/유효질량에 있으면 호출 신뢰와 선택의 결합을 새가설로 설계한다. 오차가 연산/거리 전역값에만 모이면 그 분해를 보고하고 구조 문맥 학습의 성공으로 포장하지 않는다. 사후에 모델·그룹·문턱을 바꿔 DIAG를 다시 맞추지 않는다.

검산: 전체FIT matched logprob/분포합/동일출력합산/질량불변을 독립 dense 계산과 비교한다. g_i 및 문서·호출·상태 합산을 별도 np.add.at로 replay하고, FIT 생성지원에서 사전 고정16행과 균등16행의 finite differences로 실제 matched likelihood 미분을 확인한다. 값은 입력/관측을 분리하며 feature는 과거source만 읽는다. parent/조립/causal입력은 불변감사계승.

새bounded 묶음 child30초(main15+audit15)/512MiB/thread1. 준비/hash/행열/임시공간/파일/모든실패/감사를 포함하며 결과후 cap/seed/자료/계수변경0. 실행 전에 실제code/contract/input lock 및 구현상 분해를 확정한다. 끝난 B103/B102 cap재개0. B103 비용16.693129초 및 B102 학습40.905691초/실패를 보존한다.

보호CAL/TEST/HOLDOUT/EVAL/새corpus/GPU/teacher/외부모델/유료/봉인해제0. B93 EVAL 재선택·재학습·재평가 금지. ①100%,②83%(5/6),③~⑥0%대기·목표0%·goal활성. FIT분해 자체로 다음단계나 Transformer 성공을 주장하지 않는다.


실행 전 세부 고정: 부호의 수치0오차는1e-12로 구별한다. joint125 상태와 미활성125칸을 포함한13doc×2072call×126의 모든gradient/활성action-row count를 저장한다. support는 valid후보 및 해당행관측GEN posterior>0이며 별개독립사건수로 합산하지 않는다. 양/음상태의 pooled 부호와적어도3개해당부호FIT문서를 요구하고 반대부호문서도 보존한다. 같은pairmask 대비는 실제source/donor값을 고정하지 않으므로 제3문맥의 독립반사실인과가 아니다. 이 조건에서 재사용가능오차의 후보지원만 진단한다. joint추가interaction 또는 전체관계학습의필수조건으로 확대하지 않는다.

matched 분포의 NONE/COPY/GEN합 및 valid/invalid 총량은 직접 B99 GATE_FIXED로 고정하고, 원래JOINT잔차는 원래SHARED조건부분포 위에서 동결된값을 읽는다. 현재동결JOINT를FIXED위에서재학습한모델이라고 하지않는다. 다른절제도동일하다. 원래직접 FIXED우도와zero효과를 대조한다. 한행의같은출력에여러latent가hit이면질량과posterior는모두합산하며지지개수를새정답건수로세지않는다.

FD는FIT생성비복사행에서균등16개와전체FIT균등16개의합집합(최대32행)을먼저정하고,그작은자료에서absolutegradient상위8개active call-state좌표를검산한다. 이는학습이나품질선택이아닌수치검산이다. 모든FIT 결과는진단이며bootstrap성공구간을만들지않는다. 권고 next_action은matchedJOINT gain>0 및같은pairmask의반복부호그룹>0일때 FIXED_BASE_CONTEXT_RESIDUAL 설계, 나머지는CALL_OR_GLOBAL_PREFERENCE 원인검토다. 차이가사라졌다는사실만으로gate가원인이라고단정하지않는다.


실행 전 추가 분해(결과 미관측): B103 GEN 정답의COPY가능층과비복사생성층을구별했던근거를계승한다. 모든FIT g와비복사생성행 g를별도13doc×2072call×126표로저장한다. 두표에서 고정call대비와실제learner가공유하는operator37대비를각각사전분해한다. operator풀링은source/donor위치를함께모으므로역할빈도/현재값차이의설명을배제하지못한다. 고정call부호반전은희소지원진단이며 pooled부호만으로제3문맥인과를주장하지않는다. 전체/비복사및role/operator 네관점을모두저장하고후보를결과로추가하지않는다. 다음잔차학습설계분기는matchedJOINT전체 및 비복사층이득>0, 비복사operator같은pairmask그룹의반복반전>0일때만이다. COPY가능층효과를새조립전이라고부르지않는다. 이분해는별도계수학습이나DIAG재채점이아니다. doc별bincount재사용으로전체13doc임시bin배열반복할당을줄여같은자원한도를지킨다.


최종 실행 전 확정: 앞선 단순 분기 설명은 마지막 추가 분해의 전체·비복사 이득 및 비복사 operator 반복지원 조건으로 구체화한다. 독립 감사는 네 관점의 calls/query_groups 전체 순서·상태집합·누락/중복과 활동행·행미분합 메타데이터까지 확인한다. stdout도 전체 role 통계와 비복사 operator 통계를 별도 이름으로 표시한다. 과학적 관문·자료·모델·30초 자원 상한은 변경하지 않는다.
