# B91 — 두 과거 source의 가변값 결속: 실행 전 계약

LM 장점/경로: canonical 두 source의 가역 word/field/span → 출력 틀과 값 공급 역할을 결속 → 다른 입력 값에도 같은 프로그램/θ 공유 → 실제 관측 wholeword Credit → 비복사·미관측 조합 예측 개선 → 순차③ 이후 구조총비용/Transformer 직접 비교. 이번은 단계② 개발 증거이며 목표를 표면 변형 과제로 축소하지 않는다.

## 이전과 달라지는 질문

B90 from→상수 to의 제공 FIRST/LAST 단일필드 문법에서 2개 프로그램은 EVAL964활성에도 비복사 생성hit0이었다. B91은 to 상수를 없애고 다른 source 값으로 출력이 바뀌는 결속이다. B51/B52 단일글자 bit-Fork copybias와 달리 두 wholeword source의 틀/가변 출력 조립을 actual observed word 확률에 연결한다. 일반 필드 복사 자체의 독창성 주장은 없다. 기존 봉인 suffix/cache/Cycle family의 통계·코드·실행은 재사용하지 않는다. prefix/suffix span은 current history 두 입력에서만 복사하는 실행 문법이며 corpus별 suffix 장부/모델이 아니다.

## 범위와 자원

- 기존 B77 TRAIN26/10382어절/44734기호와 노출 개발 EVAL25/9080어절/40088기호. B89 고정 실제 부모/B77 COUNT_ROUTE 유지; 원본 B90 closure 및 모든 선행 입력 불변. GPU/보호 CAL-TEST-HOLDOUT/새 corpus/teacher/유료/봉인 해제 없음.
- WATCH child wall-time 누적120초, 512MiB, numeric library thread1. main 최대90초, audit 최대30초와 남은 누적 예산. 오류 수리는 원본·실패 비용 보존, same scientific contract만 허용. 결과 보고 후보/문턱/seed/ridge 변경·후속 재학습 없음.
- 후보/θ/캐시를 TRAIN에서 freeze한 뒤 EVAL 내용을 읽는다. TRAIN 부모 OOF이며 후보/계수 전체 TRAIN 학습은 완전 OOF 선택이 아니다. EVAL은 독립 미노출 평가로 주장하지 않는다.

## 사전 제공 문법과 발견

- completed strict-Han 최근8 source, template source a와 donor source b의 distance 서로 다름. template/donor 길이1~16, 결과 최대19glyph. 입력 source가3개 이상일 때만 새 프로그램 특징 활성/후보 관측; COPY/R은 어떤 입력에서도 동일하게 유지한다. 이 past-only 조건은 donor교환 대조를 가능하게 한다.
- FIELD(a,b,template_position,donor_position,mask): FIRST/LAST 각2위치, mask는 CHO/JUNG/JONG의 비공집합7개. template word의 지정 glyph에서 donor glyph의 mask 필드를 읽어 교체한다. 합법58bit mask/patch/원 word 경계 보존. 8×7×2×2×7=1568개 사전 문법.
- SPLICE(a,b,remove,take): template 마지막 remove∈{0,1,2}glyph를 빼고 donor 마지막 take∈{1,2,3}glyph를 붙인다. template prefix가 비어있으면 불활성; donor는 take 길이 이상. 8×7×3×3=504개 사전 문법. 이것은 결과 길이가 달라질 수 있는 span 조립이다.
- TRAIN의 비복사 actual target과 같은 출력을 만드는 사건에서 candidate 등록. literal target이나 결과 단어를 프로그램 파라미터로 배포하지 않는다. target는 TRAIN 발견/계수학습에만, 예측 activation/실행에는 쓰지 않는다.
- 후보별 unique event>=2, template 전체값>=2, donor 전체값>=2, 문서>=2, 실제 복사되는 field/span 값>=2 및 실제 변경좌표의 output field 값>=2. FIELD는 template glyph와 target glyph에서 실제 달라진 같은 field의 to값이2개 이상이어야 한다. SPLICE는 template/target 최대 공통 prefix와 겹치지 않는 최대 공통 suffix를 제거한 변경 span에서, 같은 span좌표/field의 달라진 output값이2개 이상이어야 한다. 길이 같으면 old/new의 같은 위치 필드를 비교하고 길이가 다르면 새 삽입 좌표도 표시한다. 전체 copied-value 다양성과 변경에 기여한 다양성을 따로 기록한다. 이는 유한 지원에서 특정 상수치환 반례를 배제하는 필터이며 일반적 비환원성/인과적 donor효과 증명은 아니다. 같은 template에서 서로 다른 donor가 서로 다른 target를 공급한 관측 수도 진단으로 공개하되 사후 후보 필터로 쓰지 않는다. count 내림차순/descriptor 사전순 최대24. 모집단 raw/support count와 doc/template/donor/value/변경좌표 다양성 공개. 후보0도 full score/빈 모델로 종료한다.
- 역할거리/FIRST-LAST/필드/splice 문법은 사전 제공이다. 자동발견은 그 문법 안 descriptor의 지원 선택이며 실제 θ는 관측 우도로 학습. 의미 역할이나 일반 문맥 호출 정책 발견으로 확대하지 않는다.

## 비교와 학습

- REF = 원래 B71+B77 COUNT_ROUTE. COPY_TILT는 이미 동결된 B90 COPY_TILT 그대로 사용/재학습 없음. 새 TRUE/TOKEN/SWAPPED는 같은8COPY indicator+최대24프로그램 θ를 공동 학습한다.
- TOKEN_PROGRAM: 동일 grammar의 full glyph FIELD(mask7)와 SPLICE만 허용. 동일 지원/최대24. TRUE의 부분필드 전이가 일반 glyph/span 조립보다 추가로 유용한지 보는 제한된 비교다. TRUE grammar search가 더 넓으므로 matched search 또는 GLIM quality ownership 대조라고 주장하지 않는다.
- SWAPPED_VALUE: TRUE와 같은 selected descriptor/parameter 수이나 donor값을 해당 row의 현재 present source 중 template a를 제외하고 **같은 프로그램에 유효한** 거리들의 cyclic next로 교환. 원 donor 존재·원래문법가용성을 유지한다. 다른 유효 donor가 없으면 원 값을 유지하고 그 경우를 따로 기록한다. 현재 target가 source 위치를 정하지 않는다. TRAIN/EVAL에 같은 past-only 교환; 별도 θ학습. donor 교환은 정보 공급 역할 진단이며 source/target matched-representation SHUFFLE이 아니다. 원 donor와 교환 donor의 실제 값/출력이 같을 수 있고 바뀐 거리·값·출력량을 공개한다.
- native FIELD/SPLICE를 독립 Unicode/Jamo/string 실행기로 모든 record 대조한다. 같은 feature는 품질상 정확 모사 가능하므로 Jamo equal 출력으로 canonical 고유 품질을 선언하지 않는다. 소유권/총비용 비교는 후속 단계가 필요하다.
- dynamic outputs의 union에서 distinct word Rmass 한 번/같은word feature score합. Q=R exp(theta·f)/Z. EVAL parent 두 개는 각 문자 확률을 평균한 뒤 경로곱, wholeword별 평균 금지. aggregate terminalcount compiler는 B90 고정 검증 부품 그대로.
- centered observed-word NLL=sum logZ-theta·target+λ||theta||²/2, λ1, zeroθ, 무제약 L-BFGS-B maxiter200/maxfun1000/ftol1e-14/gtol1e-6. fixed features strong convexity로 ||gradient||²/2<=.01nat 인증. checkpoint를 assert 전 저장; 미인증이면 평가 중단. 이 global gap은 grammar선택 전체 최적성 아님.
- Legal output/fallback/boundary/nonHan/empty/EOS/R외질량은 B90 계약. base rest<=1e-12면 수치 미인증 중단, 사후 target 필터 없음.

## 전이·역할 계측과 사전 판정

- 전체 원문 및 past-only TRAIN 미관측 source값 존재 위치, TRAIN 미관측 ordered(template,donor)쌍 존재 위치의 full loss를 분리한다. 입력층은 target hit로 고르지 않는다.
- TRUE가 만든 실제 비복사 target hit/그중 새 ordered pair hit/복사된 field-span 값의 novelty/변경glyph novelty를 기록. TRAIN 관측 pair는 프로그램 양성 pair가 아니라 TRAIN의 모든 eligible past context의 ordered pair 전체다. target를 본 hit층은 진단일 뿐 전체 score를 대체하지 않는다.
- TRUE=SWAPPED 출력을 반복하는 활성, donor swap 출력 변화율/선택 family FIELD vs SPLICE, fixed TRUE COPY θ에서 새 프로그램 계수 제거·양수만·음수까지 추가하는 credit분해 공개. 억제만 양성을 관계 생성 성공으로 세지 않는다.
- sample: unseen ordered pair의 generated noncopy hit>=20 distinct template-source값, >=8문서. 전체 TRUE 손실 및 past-only unseen pair 손실이 REF/COPY_TILT/TOKEN_PROGRAM/SWAPPED_VALUE 모두보다 낮고, 25문서 paired-bootstrap2000(seed9101)의 재표집별 최강 대조 대비95%하한이 모두>0. unseen generated hit에서 COPY_TILT 대비 이득>0도 필요.
- 후보0 → NO_SUPPORTED_VARIABLE_PROGRAM_IN_SCOPE. 표본미달 → INCONCLUSIVE_VARIABLE_TRANSFER_SAMPLE. 표본충분/추가우위실패 → NO_GAIN_IN_VARIABLE_BINDING_SCOPE. 모든문턱통과 → LIMITED_VARIABLE_BINDING_SIGNAL. 노출개발 증거만으로 stage② 완료/구조소유권/총비용/Transformer 성공 없음.
- 기록: 실제 실행/지원/전체 원문점수/false output 손실/optimizer증명/부모replay/encoder·부모·색인·program·cache·temporary·memory·time. 측정하지 않은 총비용/전력은 미측정. 품질/기울기/속도 지표 대체 금지.

현재①100%,②83%(5/6),③~⑥0대기,목표0%,원래goal활성. 반복 횟수로 가산하지 않는다.
