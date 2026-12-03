# B102 실행 전 계약 — 공동 조립 관계 학습의 품질 판정

# B102 — 같은 관계 점수의 질량 합산 학습

실행 전 계약. LM 장점은 단어별 선택표 없이 비트 필드 관계를 여러 어절에서 공유하고, 문맥에 맞는 합법 조립을 선택해 전체 원문 손실을 낮추는 것이다. 단계② Read/Credit 변경이다. 구조가 의미를 만든다고 가정하지 않는다.

## 변경과 선행 가지의 차이

B99 SHARED 가족 gate/COPY/GEN 전역 내부 선호를 동결한다. 각 GEN 후보의 source/donor 및 가장 최근의 제3 과거 source(두 index 제외)의 glyph 관계에 따라 GEN 내부 상대 점수만 새로 학습한다. FIELD는 지정 FIRST/LAST glyph, SPLICE는 잘라 남은 source 끝과 붙이는 donor span 첫 glyph를 읽는다. source/donor 부품 및 제3 문맥의 초·중·종성 값에 대해 5종 등식 partition(all distinct, source=donor only, source=context only, donor=context only, all equal)을 읽고 세 필드 공동125상태를 만든다. unavailable tuple는 잔차0이고 후보를 제거하지 않는다.

JOINT의 잔차 β[operator37,partition125]는 실제 source/donor/context 값의 관계를 읽는다. 단어별 embedding/role teacher/word membership표는 만들지 않는다. 프로그램/source/donor index 및 위치 역할은 제공됐으며 의미 역할 발견이라고 부르지 않는다. 합성 표현 반례: source='가',donor='나'의 FIRST/FIRST/CHO 교체와 동일한 두 재료·유효 후보에서 context='가' 또는'나'를 제3 과거 source로 바꾸면, 전역 policy는 같지만 JOINT의 source=context 또는 donor=context 계수는 다른 선호를 표현한다. 이는 표현 가능성 검사이며 자연 의미·예측 양성의 증거가 아니다.

위치는 완전히 고정한다: SPLICE source glyph는 remove개를 제거한 뒤 마지막 보존 glyph, donor glyph는 take개를 붙이는 span의 첫 glyph, 제3anchor는 pair index를 제외한 가장 최근 source의 LAST glyph다. 제3source가 없거나 길이/합법성 조건을 만족하지 않으면 모든 selection arm의 잔차0. PAIR_ONLY도 이 공통 활성조건을 따른다. SHUFFLE는 관계만 바꾸고 출력/valid/hit는 원래 그대로다.

B81은 한 history의 LAST두 raw glyph guard9셀로 전체 정책을 바꿨다. B100의 관계는 각 후보의 두 재료와 독립 제3 과거 source에 따라 달라진다. B87은 선택 비트 predicate가 고정128 literal출력 odds를 보정했다. B100은2072합법 가변조립 후보 자체의 내부 선택을 학습한다. 단순 guard/셀수/shortlist 노브 재실행이 아니다.

## State/Write/Compose/Read/Credit/LegalOutput

State: 검산된 B96 BANK/B77 strict-Han 최근8 과거 source, canonical58 필드값·길이·순서; 문서 리셋. 현재 정답 보기 전 feature는 sources만 읽는다. 기존 complete-word parent R/D와 생성법은 보존한다.
Write/Credit: 모든 FIT 원문 어절+boundary 우도에서 posterior를 계산해 β를 갱신한다. 동일 출력 후보의 책임량은 합산하고 invalid는 R로 복귀한다. source/donor/context joint pattern의 같은 operator 계수에 이득/오호출 오차를 함께 적립한다. 학습되는 것은 공유 scalar score이며 비트주소를 semantic embedding으로 바꾸지 않는다.
Compose: 다른 단어·문서라도 같은 관계/연산의 gradient를 합산한다. 개별 source값·순서를 지우지 않는다.
Read: frozen B99 logρ_GEN + 관계 잔차를 후보별 softmax로 정규화, 원래 GEN 총질량·COPY/NONE 유지. τ=0이면 정확 B99 SHARED다.
LegalOutput: B96 원래 합법 joint word+boundary 분포. invalid·중복 mass 합산과 EOS/비한글/미등록 원문 경로 보존. 완성 어절 안의 latent action은 동일하다.

## 입력과 실제 학습 arms

FIT13/DIAG13은 B96 고정 분할. FIT R=B98 다른12문서 R_LODO, D=원래FIT13, DIAG R=원래FIT13. FIT-R crossfit만이며 전체 모델 엄격 OOF 아님. 같은 노출 TRAIN 개발 DIAG이며 독립 최종시험 아님. 기존 B93 EVAL 재학습/재선택/재평가 금지. 새corpus/보호자료/GPU/teacher/유료/봉인해제0.

5arm:
JOINT: operator37×joint125=4625 scalar 잔차.
PAIR_ONLY: source/donor의 초·중·종성 같음3bitmask8, operator37×8=296 잔차; 제3 문맥 제거.
ADDITIVE: source-donor/source-context/donor-context 각각8mask의 operator별 합,37×24=888 잔차; 공동 interaction 제거.
JOINT_SHUFFLE: syllable11172 고정bijection(seed10001) 후 동일 canonical 관계·4625계수·자원. 후보 출력은 원래TRUE이며 조건만 섞는 대조다. 완벽한 feature 빈도 일치 아님.
CONTEXT_GATE_ONLY: 직전두 source LAST필드 같음8+NULL9의 GEN/NONE odds9계수. COPY총량 고정/GEN 내부 전역분포 고정. 이것은 B81 재실행 primary가 아닌, 새 프로그램 선택 효과를 구분하는 보조 대조다.

모든 selection arm 벌점은 .5×FIT행 평균×각행 GEN잔차점수의 centered L2합이다. 같은 residual score가 다른 입력에 반복되면 B97의 static functional prior와 같다. 계수개수만의 ridge가 아니며 row residual 상수shift도 벌점/확률 모두 불변. context gate 벌점=.5×FIT행평균 η², 내부선택 prior와 다름을 공개한다. 시작 β=0; L-BFGS-B maxiter10000/maxfun30000/maxls30/gtol.0005/ftol1e−12. 모든 최종 모델을 저장 후 rawgradient≤.001 국소 인증; 전역 최적 보증없음. 한 arm 미인증이면 DIAG품질0, INCONCLUSIVE_OPTIMIZATION.

## 사전 판정과 감사

JOINT가 PAIR_ONLY/ADDITIVE/JOINT_SHUFFLE/CONTEXT_GATE_ONLY/frozenB99 SHARED/frozenB99 GATE_FIXED/frozenB99 COPY_ONLY/R 모두보다 전체손실≥1bit·문서bootstrap1000 seed10001 95%하한>0, 생성지원표본≥20행/5문서일 때 LIMITED_CANDIDATE_CONTEXT_GAIN. 나머지는 표본/최적화 INCONCLUSIVE 또는 NO_GAIN_IN_CANDIDATE_CONTEXT_SCOPE. 모든 대조/문서차이/비복사층을 보존한다. 원시58 배치 고유성·총비용·Transformer 우위로 승격하지 않는다.

고정 GEN 가족질량이어도 valid/invalid 내부질량을 옮기면 R fallback이 바뀐다. 따라서 동결 JOINT의 SELECT_ONLY 개입은 행별 유효/무효 GEN 총질량을 각각 B99로 복원하되 각 집합 안의 JOINT 상대선택을 유지한다. MASS_ONLY는 반대로 JOINT 유효/무효 총질량을 유지하되 집합 안 상대선택을 B99로 되돌린다. empty 집합은0으로 처리하고 COPY/NONE/gate는 보존한다. 새fit0. primary 대조에 MASS_ONLY를 추가하며, SELECT_ONLY−B99 GLOBAL≥1bit·문서구간하한>0 및 생성비복사층 SELECT_ONLY−GLOBAL≥1bit·JOINT−MASS_ONLY≥1bit도 품질 관문에 필요하다. GEN이 이미 COPY가능한 정답을 만드는 층을 별도로 기록한다. 단순 조건부 복사 개선을 새조립 선택 성공으로 쓰지 않는다.

검증: raw Unicode자모 독립 분해의 전체 TRUE관계배열 동치, target-blind 함수와 row doc/pos 정합, synthetic 동일재료/다른문맥의 표현 차이, zero residual B99동치, invalid·중복·정규화, 소표본 FD 및 전체FIT gradient의 별도 직접 합산, freeze·인증·전체 DIAG 점수/문서CI/관문. 후보조립/부모는 B96/B98/B99 immutable감사 계승. JAMO는 같은 구조정보 검사이지 독립 학습 승리대조 아님.

CPU child 누적60초/512MiB/thread1(main30+audit30), 모든 실패 포함. block256으로 score/gradient 임시공간 제한. feature 생성·부모hash·학습·예측·감사를 WATCH에 포함한다. 단일배포 비용과 개발5arm산출물 비용을 나눠 기록하며 같은품질 총비용 비교는 아직 아니다. 계약·코드·입력 실행 전 freeze; 모델·결과 감사 전 hash freeze. 일반 구현 오류만 남은 동일 누적한도에서 수리한다. λ/seed/문법/solver회수/DIAG노브 재탐색0.

①100%,②83%(5/6),③~⑥0%대기·목표0%·원래goal활성.


## B102 정확 실행 경로와 감사

B100 묶음은 자원INCONCLUSIVE로닫았으며해당main/cap재개0이다. 신규실행은Z/V/H/C의동일관계key 질량합산과정확미분으로5arm학습을수행한다. RAW58독점원리나전체LM속도개선으로가정하지않는다. 각역할및조건/모델/초기0/벌점/원문/사전대조관문은동일하며 solver 반복수 상한만 사전 변경했다. B10076회 및 B101 저장계수로 warmstart하지 않고, 새 다섯 모델 인증 뒤에만 DIAG를 채점한다.

PAIR/ADDITIVE는joint125 score의sparse선형투영이며채널합에centered prior를적용한다. 정적unavailable질량을보존한다. gate-only는같은동결GENρ의행별valid/hit질량에서9cell objective를계산한다. zero/probe16고정FIT행의loss/gradient/lp를원dense5arm과실제학습전에대조한다. 최종모든FIT행은별도dense직접합산과비교하고FD·모델freeze·인증/전체DIAG·선택/질량개입·문서CI를검산한다. 입력feature생성/부모/후보는B100/B98/B96불변검산을계승한다.

Z/V는과거입력조건의key 질량이고H는관측정답의학습/채점조회다. 미래정답을사전에보는생성표가아니다. deployment의새word주소/후보생성/부모조회는이컴파일러만으로완성되지않는다. FIT그룹계는TRUE/SHUFFLE순차사용·반납하며모든모델동결후DIAG그룹계를순차구축한다. 준비·반복fit·예측·감사·hash/파일·최고memory를watch에포함한다. 코드/모델/계약동치로새CPU실행경로를확인하며예전단일checkpoint26배관측을전체cost주장으로전환하지않는다.


## B102의 단일 변경 및 실제 종료 규칙

이전 B101은 다섯 실행 중 JOINT/SHUFFLE이 80회로 조기 종료했다. B101 CODE/모델/결과/감사는 불변 closure로 계승하며 해당 실행 재개나 warmstart는 없다. B102는 동일 모델·초기0·objective·functional prior·계수좌표·gtol.0005/ftol1e-12/maxls30·관문을 유지하고 maxiter10000/maxfun30000만 사전에 고정한다. coordinate scaling은 적용하지 않는다. 모든 모델 원래 rawgradient≤.001인 뒤 MODEL/hash를 동결하고 DIAG를 계산한다. 한 모델 미인증이면 품질 채점0.

자원: 전체 child 누적60초/512MiB/thread1. 실행 전 배분은 main30초+audit30초로 고정한다. 기존 후보의 main40/audit20 잠정 배분을, B101 실제 FIT 감사18.53초 및 이제 필요한 전체 DIAG 검산을 고려해 총한도 증가 없이 조정했다. 결과 후 상한 증가 없음. 모든 실패·감사 수정 실행도 누적한다. audit는 동일 TRUE/SHUFFLE FIT 행렬을 각 한 번 컴파일해 재사용하며 independent dense식/전체행/FD/zero/intervention/문서CI/층별관문 검사는 보존한다.

입력은 기존 exposed TRAIN FIT/DIAG, immutable B96 BANK/B98 LODO/B99 frozen comparison/B100 feature/kernel/B101 검산이다. 별도 새 corpus/보호자료/EVAL/교사/GPU/유료0. B93 EVAL 재평가 금지. 성공 주장 범위는 동일 노출 개발자료의 후보별 부품 공동관계 선택 증분이다. raw58 배치만의 소유권/독립 새문서/전 과정 이진 연산/전체LM 비용/TF 승리가 아니다. ①100%,②83%,③~⑥0%대기,목표0% 유지.
