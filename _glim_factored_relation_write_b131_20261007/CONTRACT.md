# B131: 공유집합과 공유 대상을 함께 학습

2026-10-07. 활성 GLIM GOAL의 작은 CPU 학습 진단이다. 직전 B130은 평균/N 교차 개입의 손실과 집합별 효과 차이를 확인한 progress다. 완료 판정·감사·원본 해시를 확인했다. 기본 GOAL과 기존 실험 금지는 유지한다. 실행 중인 Python 연구 작업은 없다.

## LM 이점과 가설

글림비트의 종성 부분주소로 관계를 공유하면서 종성별 차이를 보존하려 한다. 구조 주소 → 관계 Write/Credit → 조회 → 합법 출력 → 통합·총비용 → Transformer 비교의 단계②다. 가설은 집합의 평균과 자료량을 항상 함께 합치는 대신, 어느 집합에서 무엇을 공유할지 학습하면 강한 분리 기준 대비 손실을 줄일 수 있다는 것이다.

평균은 합산 count/N의 표본수 가중 평균이다. N은64/(N+64)의 부모 비중을 정하는 원시 count 자료량이다. 학습된 신뢰도나 독립 증거의 유효 표본수가 아니다. 세 opcode MEAN=0, SIZE=1, BOTH=2는 경험 평균만/자료량만/둘 다 공유한다. 새로운 벡터 embedding·pretrained model·teacher는 없다.

## 고정 자료와 계보

PROP6[0,9,13,24,28,32],CONF7[38,49,53,69,80,84,88],배포 A13/20694사건,노출 개발 B13[2,11,22,26,30,34,47,51,55,78,82,86,90]/24040사건을 유지한다. B128의 문서 제외 R/H/C/CV priors와 CONF priors를 해시 고정해 재사용한다. 신규 부모 fit은0이다. B119 codec/perm, B114 전체 A 부모, B126~B128의43개 기존 예측·기준을 고정한다. B130의 집합과 사후 우수 조합을 학습기에 주입하지 않는다.

B126~B128은 group count 합산으로 평균과 N을 함께 바꿨다. B130은 그 혼재를 분리했다. 이번은 B126~B128의 공유집합 학습 확장이다. 원리의 첫 발명으로 부르지 않는다. CFOR/B114의 조건부 count 추정과 B75의 exact 계산 공유는 선행이다. B115/B118은 제공된 전문가의 혼합·신뢰 선택이었다. 이번의 갱신 대상은 membership과 opcode이며 신뢰 장부가 아니다.

raw-positive 선택, 강한 분리 복귀, CONF 분리 기준을 함께 사용한다. 따라서 비교용 COUPLED도 같은 선택기와 기준을 사용한다. FACTORED/COUPLED의 차이는 허용 opcode뿐이다. FACTORED의 제안 수는 최대3배이며 검색 용량이 동일한 대조라고 주장하지 않는다. 개선이 있어도 새 membership/선택 경로까지 달라지므로 평균/N 분리 하나의 단독 인과 이득으로 해석하지 않는다.

## State/Write/Compose/Read/Credit/LegalOutput

State는 문서별 종성28×출력초성19 정수 count, 공통 glyph count, 동결 R, disjoint membership+opcode 프로그램이다. Write는 활성 사건의 목표 이전 두 한글 중 마지막 글자 native58 low23 종성 부분주소를 읽고 관측된 초성 count를 한 번 증가시킨다. 공백에서 두 한글 이력은 지우지 않는다. 순차 온라인 의미 학습기라고 부르지 않는다.

Compose는 count의 정수 덧셈과 프로그램 집합의 disjoint 적용이다. 종성별 count는 보존하고 집합 count는 회원 합으로 만든다. 다른 partition을 exact 합성하거나 자유로운 프로그램 합성이 가능하다고 주장하지 않는다. 학습 state의 opcode가 달라도 후보 merge는 영향을 받는 모든 사건의 현재 실제 확률에 대해 평가한다.

Read는 목표 이전 부분주소로 membership/opcode를 찾아 조건부 초성 확률을 계산한다. 종성 경험분포 E_s와 N_s, 집합 E_g와 N_g, 부모 r_C를 사용한다. MEAN은 E_g/N_s, SIZE는 E_s/N_g, BOTH는 E_g/N_g, 미기록·거절은 E_s/N_s다. p_C=N/(N+64)*E+64/(N+64)*r_C. 종성 count0 또는 집합 count0는 모든 opcode 공통 pooled 초성 복귀다. 이 예외를 문서 제외/CONF/배포에서 각각 기록한다. 목표 초성은 출력 좌표에만 쓰고 조건·자료량·membership 선택에는 쓰지 않는다.

다른 두 단계는 공통 pooled V|C와 T|CV다. tau64와 q=.5R+.5Hanmass*p_C*p_V*p_T를 유지한다. 비한글/EOS/과거 두 한글 부족은 R다. 조건부 분포 질량1과 기존 부모 정규화로 합법 공동 확률을 유지한다. 내부 초성·중성 조건의 사용을 미래 목표 누설로 오해하지 않는다. 별도 oracle 입력은 없다.

## 학습·확인·대조

각 TRUE/SHUFFLE/JAMO에서 COUPLED은 BOTH만, FACTORED는 세 opcode를 허용한다. 모두 전체 PROP 관측 source의 singleton에서 시작한다. 해당 singleton의 공유는 분리와 같으며 프로그램에서는 생략한다. 각 pair union과 허용 opcode의 전체 Q 로그우도 차이를 평가한다. count와 부모는 평가 PROP 문서를 제외한다. 현재 선택된 두 그룹의 실제 opcode 예측 대비 raw gain이 소수7자리 반올림 후 양수인 최선 제안을 합친다. 동률은(left mask,right mask,opcode) 사전순이다. selector 절약으로 음수 raw gain을 허용하지 않는다.

나머지 그룹은 변하지 않으므로 불변 pair gain cache를 재사용한다. 최대27merge, COUPLED729/FACTORED2187제안,6경로 총8748제안이다. 모든 proposal/action/state를 남긴다. greedy 경로이며 최적 분할을 보장하지 않는다. source alphabet·partition 자체는 전체 PROP labels를 사용하므로 full OOF 성능은 아니다.

각 경로의 state에서 non-singleton(mask,opcode)를 node로 모은다. 같은 mask라도 opcode가 다르면 다른 node다. CONF에는 전체 PROP count와 기존 PROP 부모를 사용한다. node 이득은 공통 pooled가 아닌 SEPARATE_C 전체 Q 대비로 계산한다. support PROP/CONF 각16 이상, node gain>30+log2(node 수+1),7문서 중 양수4개 이상을 요구한다. 30은 membership28+opcode2다. 이전 지원·문서 부호 문턱을 낮추지 않는다.

각 state에서 승인된 node만 남기고 나머지는 SEP로 복귀한다. path gain은 disjoint node gain 합이다. active 프로그램 description은7+30Kbit이며 path 벌점은description+log2(state bank 수+1)다. NONE은 프로그램 없음이며 실제 파일의 공통1byte header도 저장 회계에는 포함한다. 양수 path 이득·문서4개·해당 벌점을 통과한 가장 큰 gain-penalty 경로를 선택한다. 동률은 nodes 사전순이다. 없으면 NONE으로 SEP를 유지한다. node bank/state bank를 사후 줄여 벌점을 고치지 않는다.

각6모델을 A count로 만들고 JSON/selector를 저장·reload·동결한 뒤에만 B를 구성한다. selector는7bit header(K5+version2)와 node마다mask28+opcode2다. 모든 padding·범위·disjoint를 검산한다. count 보존·추가 group cache·opcode 저장 비용을 함께 기록하며 저장 절약은 가정하지 않는다.

새 주모델FACTORED_TRUE44열은43개 기존 대조와COUPLED_TRUE/SHUFFLE 및FACTORED_SHUFFLE 등 비동치 새 대조보다.002BPC 이상 좋고,문서 bootstrap2000 seed13101 최강이득95%하한>0일 때만 제한된 개발 관문 PASS다. 대조는49열 중44/47/48 및 기존 분리 초성7열과 동치인15열을 제외한45열이다. 새 TRUE/JAMO 팔의 정확 동치는 대조에서 제외하되 기록한다. 자연자료 노출 때문에 관문 통과도 독립 일반화·native 독점·단계② 완료가 아니다. 주모델/문턱/seed/대조를 사후 바꾸지 않는다.

## 자원·감사·종료

CPU1thread main30초/audit30초/실패 포함 누적60초,256MiB,산출물64MiB. 코드·자료·선행 closure를 첫 실행 전 LOCK한다. 각 child1회. 일반 구현 오류는 원본·비용을 보존하고 남은 예산에서만 수리할 수 있다. cap 뒤 자동 재실행·GPU·새 corpus·규모/예산 확대는 없다.

main은 native 부분주소와 NumPy 학습, audit은 Unicode/Counter와 직접 다른 문서 합으로 proposal/action/state와 CONF 전체를 재생한다. audit은 새 core/run을 import하지 않는다. 기존 frozen 부모 priors의 원본 감사 계보는 해시 재사용하며 이번에6부모를 다시 fit하지 않는다. 신규 학습 count·모델·전체 B 예측·targetblind·TRUE/JAMO·selector·shard 합은 새로 검산한다. 처음 두 활성 B문맥×11172합법 한글×6모델=134064 dense 예측을 확인한다. 모든 문맥 dense 전수검사라고 주장하지 않는다.

합성은 실제 생산 함수의 같은/다른 평균, NULL raw gain0, 빈 source/집합 복귀, 서로 다른 opcode의 disjoint 적용, cache 및 part count 합을 확인한다. 준비·보고·레드팀 벽시계/전력/단일 배포 전체 LM 비용은 미측정이다. child에는 준비·학습·저장·reload·조회·감사를 포함한다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL active. 판정은 학습 작동·CONF 채택·개발 품질·독립 일반화·총목표를 분리한다.
