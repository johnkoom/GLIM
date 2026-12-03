# B79: 프로그램–source 결속을 전체 어절 우도로 공동 학습

**NO_GAIN_IN_JOINT_BINDING_SCOPE, 원문·학습·점수 독립 감사 PASS.** 고정40회 모델의 TRUE는 COUNT_ROUTE보다1.048530bit 나쁘고 TIME_ONLY보다3.188261bit 나쁘다. 복사 총확률과 BASE확률이 모든 대조에서 같으므로, 이번 음성은 단어 선택 경로에서 발생했다. 추가 TRAIN-only 검산은 EM40이 최적해가 아님을 확인했다. 현재 프로그램 언어의 최적 성능이나 GLIM 전체의 실패로 확대하지 않는다.

## LM 장점과 새 연결

목표 경로는 `완료 canonical bit 단어 → 과거 context를 읽는 부분필드 프로그램 → source 결속 → 프로그램×거리의 전체어절 posterior Credit → 새 단어값의 선택 개선`이다. 단어 이름마다 새 관계표를 만들기보다 여러 단어가 공유하는 내부 초성·중성·종성 조건을 재사용하려는 후보다.

B37/B38은 이미 내부 frame 구별을 했다. 비트 하나를 추가한 것을 새 발명이라 하지 않는다. B38/B47/B51–58의 문자 출력 Fork/변환 보정 대신, 프로그램과 source 결속을 여러 후보로 남기고 전체어절 우도로 공동 학습한 연결이 변경점이다. 필드 비교·복사·EM은 기존 부품이며 범용 조건부 copy mixture다. 의미 query나 연산자 자동 발명은 아니다.

표현 반례 H1=`가나다 기록 가라다 기록 마나다 조회`, H2=`가나다 기록 가라다 기록 마라다 조회`에서 A=가나다/B=가라다의 자기 anchor=기록·query=조회·거리는 같다. B78의 두 COPY 경로 상대 odds는 변하지 않는다. B79의 lag2/INNER2 reader와 source INNER2 초성 비교는 A/B 결속을 다르게 만든다. reader 자신의 마나다/마라다는 source시간제약으로 제외한다. 이는 인공 법칙의 표현 확인이며 자연 원문에 그런 규칙이 있다는 증거가 아니다. 전체 glyph와 자모도 이 반례를 풀기 때문에 강한 대조를 둔다.

## 고정 실행 계약

같은 노출 TRAIN26/EVAL25, B71 부모, B77 COUNT_ROUTE, 최근8 완료 pure-Han word, 원문 empty/비한글/whitespace/EOS와 전체어절 likelihood를 사용했다. 개발 평가이며 독립 최종 확인이 아니다. EVAL 의미 파싱은 CODEBOOK/PROGRAMMES/TRAIN_READS/TRAIN_MATCHES/FIT_TRACES/MODELS의 TRAIN_FREEZE 뒤였다. 메타데이터 hash 읽기와 의미 파싱은 구분한다.

word의 실제58bit frame을 순서대로 packed integer에 넣고 FIRST/LAST/INNER2를 shift/mask로 읽는다. INNER2는 길이>=3, 비한글/없는 frame은NULL이다. reader는 현재 target전 rawchunk lag1/2/3, source는 reader보다 먼저 완료된 occurrence여야 한다. 완전 CHO/JUNG/JONG 필드는 header와payload를 함께 비교한다. 3lag×3contextframe×3sourceframe×7mask=189개 프로그램이다. 언어는 사전 고정, 단어 이름은 프로그램 주소에 없다.

ROOT expert는COUNT. expert(r,j)는결속하면COUNT의총COPY질량을sourcej에주고불결속이면COUNT로복귀한다. BASE질량은항상동일하다. 중복word는질량합, wholeword+실제경계와EOS는같은기존공동분포다. πROOT+π[r,j]를초기.5/.5균등,prior의사관측총1,40회EM으로학습했다. 책임량은BASE/COPY와프로그램×거리latent를함께포함한다.

비복사TRAIN행은모든expert likelihood가같아목적의상수항이다. 이를뺀copy-positive EM이며full-rowEM40과같은갱신경로라고하지않는다. 전체목적과상수차이를독립검산했다. 모든EVAL행은채점했다. frozen모델의학습·언어·prior·회차·seed·문턱을결과후변경하지않았다.

## 전체 예측 결과

40,088기호·9,080chunk에서BPC가낮을수록좋다. 모든추가절약의기준은고정COUNT_ROUTE다.

| 모델 | BPC | COUNT 대비 절약 bit |
|---|---:|---:|
| COUNT_ROUTE | 5.825670083 | 0 |
| TRUE | 5.825696239 | -1.048530 |
| TIME_ONLY | 5.825616707 | +2.139731 |
| GLYPH | 5.825683219 | -0.526590 |
| SINGLE_FIELD | 5.825706325 | -1.452884 |
| SHUFFLE | 5.825680825 | -0.430622 |
| JAMO | 5.825696239 | -1.048530 |
| TRUE_SWAP | 5.825695011 | -0.999311 |

TIME_ONLY는같은frame유효성과시간제약만쓴다. GLYPH는7mask를모두전체glyph일치로반복하여같은1,513배열용량을가지나유효함수가족은27프로그램이다. SINGLE_FIELD는81프로그램/649expert라언어용량과prior배분도다르다. 그대조하나로복수필드결합의유일필요성을말하지않는다. SHUFFLE은seed7901의합법glyph→canonical codebook permutation이다. JAMO는동일정보의3자모로별도matching/fit을했고TRUE와bitexact하게같았다.

TRUE_SWAP은**프로그램별시간/frame eligible집합 안에서만**flags를역순재결속했다. 입력의시간/유효frame/match수는보존한다. EVAL에서298,506chunk-programme의실제flag배치가달라졌다. 결속을해체했는데TRUE보다오히려0.049219bit좋다는고정진단이며일반적교환우위는아니다.

TRUE−COUNT 문서95% CI는[-2.854110,+0.791562]다. 각bootstrap재표집에서가장좋은비TRUE대조를다시고른CI는[-7.288588,-0.502571]이다. 사전전체/관측전unseen-pool/두CI관문은미달했다. TRAIN밖실제copiedtarget103종류·25문서(141사건)는표본조건PASS다. 원문substring/형태소격리를뜻하지않는다. 새값복사층의TRUE−COUNT는-0.262804bit다.

비복사EVAL에서TRUE−COUNT합은7.75e-14bit의반올림차이뿐이다. 모든모델의BASE와총COPY질량은보존됐다. 따라서이득/손실을거짓호출확률보정에돌릴수없고, 고정COPY질량의선택차이로읽는다. TIME_ONLY의관측+2.139731bit가독립일반성능우위의입증인것은아니다.

## 적용량과 구성

TRAIN/EVAL복사양성은각260chunk다. TRUE는TRAIN양성243chunk에서어떤결속을만들었다. 전체TRAIN9,961/EVAL8,716chunk에결속이있고incidence722,666/631,889개,TRAIN양성에서관측된프로그램×거리cell은1,171개다. **어떤결속이있다는것과맞는source가결속됐다는것은다르다.** 입력이없어서실행을못한후보는아니다.

ROOTweight는TRUE.408965/TIME_ONLY.558423/GLYPH.511215/SINGLE.363235/SHUF.483905다. 이는frozenlatent혼합계수이며전체실제COPY확률이나program순수인과기여율이아니다. canonical은주소만으로끝나지않고필드mask Read에실제로쓰였다. 동시에같은3자모정보로동일예측이가능하므로GLIM고유품질은주장하지않는다.

TRUE는1,513scalar/float64payload12,104B, SINGLE은649scalar/5,192B다. 프로그램/codec/wordcache/부모/중간배열까지합친배포총비용·packed추론속도·전력우위는미측정이다. 58bit라는고정폭만으로자모/Unicode보다싸다고하지않는다.

## 독립 검산과 실제 비용

smoke는표현반례·reader자신제외·현재target미사용·densejointresponsibility·혼합질량·음성상수·eligibleSWAP을PASS했다. 독립audit는rawregex로19,462records/readers/source원문위치를재구성,11,172codebook과완전field분해를검사했다. nativeMASK와별개Unicode자모비교로6개matching을재구성하고explicitlatentexpert행렬로6×40회EM을재생했다. 최대π오차2.28e-15,모든점수/질량/문서CI/최강대조bootstrap/판정PASS다. 기존부모·COUNT·전체어절/경계검증은hash재사용했다.

본smoke1.255693+main9.954145+audit11.034139=22.243978초다. 추가TRAIN진단의최초실패.624731초와수정재검산.744682초까지 **총23.613390초/120초**,5시도다. peakworking486,412,288B/peakpagefile509,149,184B로512MiB이내다. 큰dense행렬은독립감사의임시비용이며효율이점으로해석하지않는다. GPU/새corpus/보호자료/외부teacher/봉인재실행없음.

## TRAIN 최적화 진단과 다음 결정

마지막TRUE EM갱신의목적개선은.220869nat였다. 그상태를최적해로가정하지않고, 모델/EVAL불변의TRAIN-only읽기계약을별도로잠갔다. TRUE는TRAIN에서COUNT대비+7.196321bit지만EVAL에서는-1.048530bit였다. 따라서더맞추면자연평가도반드시좋아진다고하지않는다.

concave정규화mixture목적의simplex gradient를계산했고,TRUE의tangent gap20.886614nat는남은최적목적개선의**상계**다. 확보가능이득하계·EVAL이득상계가아니다. 사전ε=.001의feasible gradient방향에서TRAIN정규화목적이+.020792nat좋아짐을확인했으므로EM40은최적해가아니다. probe를모델로저장하거나EVAL에적용하지않았다. TIME_ONLY의gap은9.139079nat였다.

초기절대ε=1e-7/큰log목적값차분검산은TIME_ONLY오차1.62e-5가허용1e-5를넘어실패했다. 원본source/POST계약/POST_LOCK은post_v1,실패WATCH_04는그대로보존했다. 경계상대step과log1p비율차분으로수정한18검산의최대오차2.70e-10으로PASS했다. 허용오차를풀거나MODEL/RESULT/AUDIT를고친것은아니다.

[레드팀한명](GLIM_B79_공동결속_레드팀_2026-10-04.md)은고정EM40의실패를인정하고,이프로그램언어의최적효과실패로읽는것을반대했다. 다음첫질문은조건부호출보다**TRAIN최적화정확도확인**이우선이다. 다음묶음은정확도/예산/대조를TRAIN기준으로먼저고정하고충분히최적화한모델을freeze후한번평가해야한다. EVAL로회차를고르지않는다. 이후조건부프로그램호출은별도가설이며전역π가유일실패원인이라고가정하지않는다.

이번고정EM40묶음은종료다. 예측결과와미수렴진단을모두보존한다. 모든필드비교/관계학습을영구금지하거나사후λ/lexicon변경으로이번판정을구제하지않는다. 새최적화실행은현재기록에서는미실행이다.

| 순차 단계 | 달성률 | 상태 |
|---|---:|---|
| ① 비트 표현·합법 입출력 | 100% (4/4) | 완료 |
| ② 관계 학습·문맥 선택 | 83% (5/6) | 현재 |
| ③ 통합 알고리즘 | 0% | 대기 |
| ④ 구조 연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |

83%는기존체크리스트다. 이번구성:실제native필드Read/프로그램×source공동Credit/고정COPY질량/전체원문평가/독립감사/미수렴확인완료. 품질관문은미달,목표완성도0%,기존goal활성.

원본은 `_glim_joint_binding_b79_20261004`의CONTRACT/LOCK/core/smoke/run/audit/CODEBOOK/PROGRAMMES/TRAIN_FREEZE/TRAIN·EVAL_READS/MATCHES/MODELS/FIT_TRACES/EVAL_THETA/PREDICTIONS/RESULT/AUDIT/POST_CONTRACT/POST_LOCK/post_fit/POST_FIT/post_v1와모든WATCH다. RESULT SHA256:`e56627052cecc5379b76e15d7d36901f97388eaaea289f12c2da09703a015c48`.
