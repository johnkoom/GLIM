# 학습한 어절 경계 전이: 준비 범위

이번 작업은 source 작성·정적 구조 검사·수학 및 계보 검토다. 자연 입력·fit·rollout·Credit 실행·새 점수·GPU는0이다. AST/compile1회, CPU10초, 결과1MiB 이내다. 기존 결과·잠금·GOAL은 수정하지 않는다. 준비 완료는 실행 허가가 아니다.

## 목표와 로드맵

LM에서 기대하는 장점은 현재 두 어절을 넘어 오래된 문맥의 구분을, 전체 어절 주소 표를 다시 조회하지 않고 작은 상태에 공유하는 것이다. `원문 관측 → 학습된 경계 전이δ → 동결 상태의 전체 원문 이득 → 새 단어군·문서 재현 → 구조 및 전체 비용 대조 → Transformer 동일 예산 비교`로 연결한다. 현재②83%(5/6)의 마지막 재현 조건은 유지한다.

입력은 각 유효한 한글 어절 마지막 글자의 선택 비트 하나다. 어절 내부 순서나 모든 내용을 학습하는 후보가 아니다. q는정수0/1이며 입력 embedding이 없다. 네 함수의 새 대수나 세계 최초 발명을 주장하지 않는다.

## 바뀐 메커니즘

직전 재귀 전이는 모든 글자에서q를갱신하고 첫 단일 편집부터 벌점을 갚아야 했다. 순서합성 어절 함수는 입력 비트 두 개가f(0),f(1)을 직접 공급하고 이전 두 어절을 합성했다. 새 후보는 어절 경계에서 전체δ를 예측 손실로 고르고 여러 어절에 누적한다. 경계 latch와 완성된 전이표 선택을 동시에 바꾼 후보라 둘 중 하나의 인과적 기여는 후속 분해 없이는 분리하지 않는다.

δ는 2상태×입력3분류의 후속 비트 6개이며 가능한 표는64개다. 입력0/1은 유효한 한글 어절 마지막 글자의 선택 비트다. 입력2는 비한글이 섞인 비어 있지 않은 어절이다. 빈 chunk는 별도EMPTY로 기록하고, 재귀 모델의 q는 그대로 유지한다. 빈 chunk는 이전 두 어절의 유효성에는 invalid로 기록한다. 이 방식으로 부모의 chunk 계약을 유지하면서 연속 공백을 학습 전이로 만들지 않는다. ONE_STEP/TWO_STEP은 빈 chunk까지 포함한 최근 창을 q0에서 재생하므로, 창이 바뀌면 q도 바뀔 수 있다. 이 창 절단과 재귀 모델의 EMPTY 고정 유지를 구분한다.

## 부품

State에는 q1비트, 미완성 어절의 lastbit/started/valid, 이전 두 chunk의 유효성이 있다. 현재 구현은 세 모드 모두 최근 두 chunk의 입력 종류도 저장한다. RECURRENT에 필요하지 않은 이 저장도 현재 비용에 포함한다. 실제 State를 q하나라고만 회계하지 않는다.

Write: 정답을예측한뒤현재글자를pending에쓴다. 공백이면완성된어절조건으로δ를적용한다. 빈chunk는q유지. EOS는pending만종료하고q·이전chunk를유지하며문서시작에서reset한다. 비한글은미지의의미주소가아니라입력종류2다.

Read/LegalOutput: 이전두chunk가비어있지않고모두한글인집단에서만q의C19count를기존원문확률과합친다. word-start등나머지eligibility는재사용parentrow의계약이다. V/T·비한글·경계·EOS는기존합법원문출력을보존한다. 새parentrowadapter와독립검산은아직미구현이다.

row에는 실제 y, observed_code, parent_word_start_eligible, c, fixed_probability가 필수다. parent_word_start_eligible은 현재 정답 이전에 prefix가 비어 있고 이전 두 chunk가 비어 있지 않으며 이미 한글 두 글자를 관측했는지를 뜻한다. 현재 출력이 한글이고 이 조건이 참인 경우만 c=(y-44032)//588이며, 나머지는 c=-1이다. strict 두 한글 어절 조건은 새 Clock이 추가로 제한한다. validate_rows는 원문의 이전 글자로 parent eligibility를 독립 재구성하고 field/flag/C 범위를 확인한다. fit/refit/frozen_loss는 이 검사를 호출한다. credit 직접 호출자는 검사를 먼저 해야 한다. 이 검사는 CODEC의 실제 payload나 부모 확률 출처를 증명하지 않는다. c>=0인 row의 lexical_probability/han_mass/prior_c/tail 및 조건부 분해는 새 adapter와 별도 감사가 검증해야 한다.

Credit: 동일한PROP문서에서문서제외C19count의원문손실을최소화하는전체전이표를선택한다. inputshortlist도동일PROP에노출되므로독립OOF라고하지않는다. 개별편집/후보에surrogate벌점으로진입을막지않고동결CONF·B대조에서실용이득을검증한다. 이는선택규칙변경이며기존벌점을사후낮춰이전판정을바꾸는것이아니다. 노출된개발선택의낙관성과검증표본의한계는남는다.

Compose: 학습후고정δ를문서의어절사건순서로적용한다. 각입력의두상태후속은기존C0/C1/동일/반전중하나다. 따라서유한함수대수는기존어절함수와같고,달라지는부분은조건별함수의학습과eventclock및누적범위다.

## 가장 가까운 계보

기존글자재귀전이의첫편집/글자clock,고정어절함수의입력공급함수,PCBR/어절연결/형태전이의끝형태주소,DHBA의OR포화와비교한다. Cycle15의finiteautomaton/programsearch환원은여전히유효하다. ALERGIA/RPNI의prefixtrie병합이나교사label을재개하지않는다. 기존봉인을해제했다거나전체역사비중복이라고하지않는다.

## 필요한 강한 대조와 실행 전 미정 사항

RECURRENT,ONE_STEP,TWO_STEP을동일shortlist·출력식·2상태언어에서각각독립선택한다. TWO_STEP은매경계마다q0에서최근두chunk만같은δ로재생한다. RECURRENT가고른δ를동결한뒤TWO_STEP/ONE_STEP으로잘라출력통계만재학습하는진단도별도사전등록할수있다. 정적SOURCE/CONTEXT/PAIR와ROOT/기존전체어절최강대조도필요하다. 단순대조와의품질차이를장기문맥의단독인과증명으로과장하지않는다.

TRUE/JAMO/SHUFFLE은각각독립선택한다. 같은TRUE조건을JAMO의C/V/Tdecode+fieldmembership으로정확히모사하는MATCHED_JAMO도구현해야한다. 동일event값·δ·parent·count이면두예측은정확히같아야한다. 이등가대조보다TRUE가품질로이겨야한다는불가능한gate를만들지않는다. native단일비트와JAMO단일비트의조건언어는같은정보라도표현력·고정귀납편향이같지않으므로그차이를bit독점우위로읽지않는다. 물리비용이득은변환·코드저장·조회·reload를포함한별도측정이필요하다.

shortlist≤12,RECURRENT≤768/TWO_STEP≤768/ONE_STEP≤96개,3표현합4896개전이표Credit다. 각fit의공통baseline1회를포함하면9회추가/총4905회다. fixed-δtruncation·정적대조·CONF/A통계refit은별도예산항목이어야한다. 보호된새자료를이번초안이승인하지않는다.

이준비는runner,phasefreeze,parentadapter,독립Unicode/eventclock수치감사,감시기,최종효과문턱·실행시간/메모리계약이없다. 이전자료사용여부와미노출입력보호도새실행계약에적어야한다. 현재READY가아니며자연실행승인을아직요청하지않는다.

수학적상태차이검사는초기상태·최근두어절을같게두고더오래된prefix만바꾼경우를보되,그차이가실제새입력의예측이득을뜻하지않음을보존한다. 품질gate통과후에만새입력재현으로이동한다. 무이득이면이한비트/2상태/경계언어범위의방향을닫고bit·K·seed·벌점수리로무한반복하지않는다.
