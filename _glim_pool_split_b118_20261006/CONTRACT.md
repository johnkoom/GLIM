# B118 출력 연결의 신뢰 공유·분리 입도 학습

전체 GOAL 계속 요청의 작은 CPU 개발 진단. 직전 B117은 실제 알고리즘/점수/전수 수리감사와 예측 손실분해를 완료해 다음 행동을 바꾼 progress다. 최종 목표는 자연 LM 품질 또는 총비용 이점 및 동일 조건 Transformer 초과이며 이번 부품으로 대체하지 않는다.

LM 기대 장점: canonical 현재 종성 부분주소로 후속 관측을 공유하면서, 어떤 출력 연결에서 신뢰 증거를 문맥별로 나눌 가치가 있는지 학습한다. 모든 연결을 세분화해 신뢰를 처음부터 배울 때의 손실과 무조건 합쳐 문맥 차이를 잃는 손실 사이를 실제 관측으로 선택한다. 비트 구조 공유 → 신뢰 입도 학습 → 전체 개발 예측 → 독립 이전/구조 기여/총비용 → 통합/확대 → Transformer 비교 경로다. 입력 종성 partition이나 의미 역할을 새로 발견하는 실험은 아니다.

## 계보와 고정

B117 NODE_GLOBAL은 TRUE source별 공유 전문가를 유지하며 신뢰 key의 source_context만 제거했다. NODE_TRUE가 GLOBAL보다473.377bit 좋았지만 FIXED_FIELD/FIXED_JOINT보다116.865/388.814bit 나빴다. 다음 질문은 신뢰의 두 고정 입도를 원문 우도로 함께 선택할 수 있는가다. 초기 g/decay/bin/문턱을 수리하지 않는다.

HCTW 원시 이름은 Hangul Character-Transposed Writer이며 전체 비트 사건을 글자 depth별 rail로 전치한 exact Writer다. B118은 그 Writer/SDTL/RPPER/DCL backend를 실행하지 않는다. BCTM은 neural body에 depth1..16 recursive Witten-Bell PPM을 결합한 봉인 실험이며 이번은 가변 길이 suffix/count 확장이나 해당 body/자료 재실행이 아니다. B105는 제공된 한필드/pair-mask/joint125 feature의 연산 잔차를 원문 NLL로 fit하는 모델이다. 이번은 이미 동결된 B114 출력 전문가에서 두 신뢰 입도의 확률 자체를 계층적으로 혼합한다. 9월22일은64입력후보 bank 신뢰/선택 계산이며 이번은 출력 조건노드의 증거 입도다. 범용 Bayesian model averaging 원리를 재사용하고 새 수학/세계 최초/GLIM 독점 연산으로 주장하지 않는다.

입력은 기존 B71 A13 20694기호에서 만든 B114 R/공유 MODEL/PARENT/CODEC/PERMUTATION, B13 노출 개발24040기호. B117 core와 별도 Unicode reference를 읽기 전용 재사용한다. B115 최종 SUPPORT gate와 A prefix support를 추가 강한 동결 대조로 읽는다. 모든 전문가/TAU64/필드순서/active/순열11401/초기신뢰.5/문서별history 및 credit reset 고정. base fit0. 보호 EVAL/CALTEST/HOLDOUT, B116 본문/확률/문서점수 재사용, GPU/pretrained/teacher/유료/새 corpus/봉인 재실행0. 이전 결과의 aggregate metadata 확인은 허용한다. 새 독립 평가는 아니다.

## State/Write/Compose/Read/Credit/LegalOutput

State는 B114 과거2문자/현재prefix/직전완료2어절, 동결count 및 희소 신뢰 로그 장부다. 각 문서 초기 모든 신뢰 .5. 출력 노드 j=(field_stage, output_prefix)는 C에서 빈 prefix, V에서 C, T에서 C,V다. source z는 이미 관측한 현재 마지막 글자의 종성 mask다.

R의 같은 관측 전 history에서 r=R_y,h=R_Han,a=R_C,b=R_CV. 두 조건 전문가 r_f=(a/h,b/a,r/b), s_f=B114 TAU64 조건부chain. POOL node j는 모든 z에서 그 조건전문가 R/S 증거를 합산한다. SPLIT node(z,j)는 z별로 분리한다. 둘 다 source별 s_f를 그대로 사용하며 입력 종성 조건을 제거하는 실험이 아니다.

Read: g_P와 g_L은 각각 이전 R/S 누적 우도에 대한 균등prior posterior. p_f=(1-g_P)r_f+g_P*s_f, l_f=(1-g_L)r_f+g_L*s_f. 상위 출력노드 j에서 이전 p_f/l_f 누적 우도 L_P,L_L로 w=exp(L_L)/(exp(L_P)+exp(L_L)). q_f=(1-w)p_f+w*l_f. Q_Han=h*q_C*q_V*q_T, 비한글/EOS=R. 각 출력 경로의 모든 신뢰는 현재 전체 글자 관측 전에 고정한다. 출력 C/CV로 노드를 조회하는 것은 조건부 공동분포의 인수이며 정답을 입력feature로 미리 쓰는 것이 아니다.

Credit/Write: 전체 글자 예측을 먼저 채점한 뒤, active Han 실제 경로 세 개에서 POOL R/S log우도, SPLIT R/S log우도, 상위 p/l log우도를 각각 갱신한다. 현재 글자의 C/V/T 사이에는 신뢰/부모/history 갱신0. 두 내부 모델을 같은 실제 조건부 사건으로 학습하고 그 예측 두 개를 상위 혼합의 증거로 삼는 표준 계층 모델이다. 같은 글자 우도비를 세 노드에 중복 복제하지 않는다. 비한글/EOS credit0, history는 전체 글자 관측 후 전진. R/shared 빈도 변경0, g·prior·decay·sharing scope 탐색0.

Compose는 동결 빈도와 로그 증거 합산이 가능한 범위만 말하며 임의 구간 예측/history exact합성이나 의미 상태 합성을 주장하지 않는다. LegalOutput은 모든 조건분포 혼합이 정규화/양수이므로11172 Han총질량 h, 비한글/EOS R 및 전체Unicode scalar+EOS 정규화 보존. 미관측context/C/CV fallback은 원래 R 조건분포다.

## 사전 고정 17 대조

0~9: B117 R/FIXED_JOINT/FIXED_FIELD/JOINT_TRUE/NODE_GLOBAL/NODE_TRUE/NODE_STATIC/NODE_TOKEN/NODE_SHUF/NODE_JAMO. 같은 현재 B13 pass에서 원래 알고리즘을 그대로 실행하고 전24040 저장 확률과 비교해 inherited implementation을 검증한다. 원본 B117 코드는 변경하지 않는다.

10: B115 SUPPORT. prefix지원은 A에서 동결한 관측 전 prefix방문수, bins0/1~3/4~15/16+, 최종 네 g 그대로. B115와 B114 R/TRUE 공동분포 동일이므로 .5joint 대신 g만 읽는다. SUPPORT는 B115 A내 중첩fit13회에서 신뢰를 배우고 평가 중 동결된 대조이며, 새 후보의 B문서내 online 신뢰와 학습량/프로토콜이 같지 않다. 강한 알려진 대조로 포함하되 순수 online 자체의 인과 대조는 NODE/POOL와 FIXED_FIELD다. 그 원래 학습 비용은 B115 계보에 있다.

11~15: HIER_TRUE/HIER_STATIC/HIER_TOKEN/HIER_SHUF/HIER_JAMO. TRUE source는 native58종성mask, JAMO별도동결count/종성index, STATIC0, TOKENexactcodeword, SHUF가역glyph순열 후종성. 출력fieldchain은 모두canonical C/V/T이며 같은 자료/순서/초기값/reset/피드백을 사용한다. TOKEN더큰context공간과SHUF점유불일치 한계 유지. JAMO같으면 native58고유품질 이점0.

16: FIXED_HIER_TRUE. POOL/SPLIT 내부 신뢰는 HIER_TRUE와 동일하게 계속 학습하되 상위 혼합만 .5로 동결한다. 내부 갱신은 상위 혼합량에 의존하지 않으므로 동일 내부 장부를 공유해도 두 알고리즘과 같다. 단순 앙상블과 상위 입도 학습의 효과를 분리하는 대조다.

HIER_TRUE가 [0,1,2,3,4,5,6,7,8,10,12,13,14,16] 각대조보다 전체BPC .002 이상 개선, 13문서2000재표집 seed11802에서 매회최강대조 대비bit이득95%구간 하한>0이면 primary PASS. 하나라도미달 NO_GAIN_IN_SCOPE. primary실패후 하위 양성은 범위로만 보고하고 후보교체/g/prior/reset/seed/문턱 수리 없음. 기존 반복노출B의개발관문이며 독립 이전/구조 소유권/전체비용/②완료/Transformer승리 아님.

## 수학과 전수 감사

각 출력 노드 상위누적혼합 우도는 (prod p+prod l)/2. 그래서 해당 노드의 POOL/SPLIT 알고리즘 중 사후최선보다 최대1bit 추가손실. 이는 각 전문가 자체가 과거관측으로 변하는 경우에도 predict→update 순서의 telescoping으로 성립한다. 양수조건분포 혼합 및 conditionalchain 정규화는 B117과 같다. 방문노드가많거나 우도전이가나쁘면 총손실/용량/비용 우위는 보장되지 않는다. 상위입도 선택은 사람이준 두입도 사이의학습이며 새로운 공유단위 발견이 아니다.

Unicode/Counter 별도 구현으로 A 부모/5공유hist를 복구하고, B115 prefix지원과동결gate를 직접복구/비교한다. B13 전24040기호 17arm 관측전확률/최종문서credit/점수/CI/primary/status 및0~9 B117 저장확률 재현을 검사한다. 모든 상위/내부 노드의 실제혼합 누적손실과logaddexp 일괄증거 동일성/1bit경계 검산. 첫B문서pos>=32,>=128 첫activeHan 두개 깊은복사 pretarget snapshot에서17arm×11172전음절 양수/질량/Read무변경/비한글EOS검사. 미관측C/CV 강제fixture, encoder11172왕복 및별도JAMO동치 포함. B117 shallow dump_books를 snapshot저장에 사용하지 않는다.

주agent 별도수치구현·실행과 단일읽기전용 redteam 계약/코드/판정 검토를 구분한다. main30초+audit30초 누적60초CPU1thread/working-private-commit256MiB, JSON각64MiB/총산출물64MiB. 모든WATCH실패 포함. 문서별credit파일은그때직렬화해 archive전체를동시에메모리에두지않는다. cap도달시main재시작/증액/부분이어fit0. 같은계약의구현오류만원예산내보존수리가능, 자연결과보고알고리즘수리불가. 준비/compile/읽기검토/보고벽시계별도, 전체LM속도/저장/전력효율 주장없음. 추가pool/local/branch상태와직렬화byte 모두보고한다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%·전체GOAL활성.
