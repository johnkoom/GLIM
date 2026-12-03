# B128 부모 R까지 문서 제외한 관계 Credit

2026-10-07. 활성 기본 GOAL 유지. B127은 제한된 공유집합 CONF채택·최강품질실패·삭제악화를 실제로 확인한 진척이다. 이번은 그결과의 단독원인을 확정하지 않고, PROP Credit에서 부모R의count까지 평가문서를 제외했을 때 학습집합과 실제개발 예측이 달라지는지 묻는다.

LM 이점 연결: native 종성 부분주소→미래에 유용할 관계 count 집합의 Credit→문맥 관계 공유·합법 글자 확률→통합·총비용·Transformer 동일예산 비교. 자기문서가 이미학습된R에 가려 새로운관계 이득이 왜곡되는지는 아직가설이다. 작은원인진단을전체목표로대체하지않는다.

## 계보·대조·변경

B66은 G/H/N 보정의 문서제외 조건선택, B115는 별도문서에 학습한R/S의support구간 혼합선택이었다. B124~B127은 branch/pool count 문서제외지만 R는 전체PROP학습이었다. 새원리는문서제외자체가아니며 이번변경은 **B127 count집합 학습기의 모든R/한글/C/CV prior를 평가문서제외부모로 일관되게 바꾸는 것**이다. B127의학습·CONF·배포·독립감사·closure를 INCLUDED 대조로 그대로재사용하고 그경로를다시선택하지않는다.

source3종 TRUE/SHUFFLE/JAMO,field3 C/V/T,mode2 MERGE_ONLY/MERGE_DROP,WHOLE/PARTIAL 기록4팔은B127그대로다. selector7+28Kbit/마지막DROP35bit,rawcache,양수Credit소수7,tau64,지원16,node/path CONF벌점공식·문서부호·동률·집합범위·A배포정책·최강품질문턱을바꾸지않는다. 새로운node/path bank수는변경된PROP경로에서나오는내생값이며공식을수리하는것은아니다.

## 데이터·부모 제외

동일 PROP6[0,9,13,24,28,32]/10668,CONF7[38,49,53,69,80,84,88]/10026,A13/20694,반복노출개발B13/24040. 새자료/B116노출문서/GPU/teacher/외부모델/유료0.

PROP의각문서를평가할때 나머지5문서만으로R의U/c1/c2/u/RECENT count를새로학습한다. 총6credit부모fit. 기존native문자/단어key와상태활성·정규화는유지한다. 해당heldout문서의모든원문사건에R,H,C,CV prior를계산·저장하고 branch/pool도그문서를제외한count로확률을계산한다. 자기문서를뺀것을과거시점만학습한prequential로부르지않는다.

새부모의compact native JSON,fit문서ID/기호수/heldoutID/시간/hash·rowmeta,기존INCLUDED와새EXCLUDED prior행렬을보존한다. count저장·reload·prior계산·감사는WATCH예산안이다. parentfit코드는B111의실행부품만사용하고 옛whole-successor split학습기는실행하지않는다. 6fit은source팔사이에서공유한다. 최종A부모는새로학습하지않고동결B114부모를유지한다.

CONF R는기존전체PROP부모이며CONF문서는그부모fit에없다. CONF branch/pool도전체PROP count다. Acount재집계후개발R는기존전체A부모로유지한다. PROP source alphabet과partition/selector는전체PROP관측및평가label로학습되므로 **full OOF 성능·독립최종평가가아니다**. 원시절대PROP점수는R가달라져다른문제이며 INCLUDED점수와차이를순수관계gain이라고부르지않는다. 각자의pooled상대gain·경로·동결배포의matched개발차이를구분한다.

## 실행계약

State/Write/Compose/Read/LegalOutput은B127계약그대로다. canonical58 low23 종성 길이+payload→28정확주소→학습membership→한stagecount,다른2stage공통,Q=.5R+.5Hanmass×pC×pV×pT. 출력native가역field지표는count좌표이며embedding없음. lookup은실제로존재한다. 미기록/미관측source는pooled,빈prefix는parentprior,배포전체빈그룹은pooled,비한글/EOS/과거두한글미충족은R. target전field/groups동결,조건부C/CV prefix로합법확률과Han질량보존. 다른분할간exactcompose·새장거리역할은주장하지않는다.

새RLOO12모델을source3×field3×mode2새학습18경로로만든다. 탐색총13617제안/field M729,D784·action27/28 상한. 모든birth/node/path/모델selector/reload/공통poolhash를동결한후B구성. INCLUDED31대조는B127동결예측에서읽는다. 모델명RLOO_M/D_WHOLE/PARTIAL로구분한다.

등록주모델RLOO_D_PARTIAL_TRUE34열은 주모델34열과동치JAMO42열을제외한41대조보다.002BPC이상좋고 문서bootstrap2000회seed12801의최강이득95%하한>0일때LIMITED_PARENT_EXCLUDED_CREDIT_GAIN,아니면NO_GAIN_IN_PARENT_EXCLUDED_CREDIT_SCOPE. 독립일반화·native고유품질·TF성과가아니다. matched팔차이,부모실측값차이,선택변화,CONF채택여부도각기남긴다. 사후C/팔선택·새벌점·seed·지원수리없음.

CPU1thread main30초/audit30초/실패포함누적60초,256MiB,64MiB. 부모6fit및source18학습·저장·reload·개발예측포함. 새LOCK뒤각1회. cap뒤재개/확대없음. 승인범위내구현오류는원본보존후남은예산으로만정확성수리. 준비·보고·레드팀벽시계/전력/전체LM비교미측정.

## 독립감사와판별

신규core를import하지않고B127의Unicode/Counter참조함수·다른문서직접합으로새경로/CONF/12모델예측·denseHan·selector/padding/targetblind/shard/TRUEJM/안정·무관계·빈자료·마지막DROP35를감사한다. 6heldout마다독립Unicode부모count를재구성해native저장부모의모든key/count/N과heldout문서fit배제,새모든R/H/C/CV prior를비교한다. INCLUDED prior와CONF도별도재구성·비교한다. 신규core import없음. 옛31대조는B127감사계보/hash재사용,모든과거코드전수재감사아님.

①100%(4/4),②83%(5/6체크리스트),③~⑥0%대기,최종0%GOAL활성. 부모제외실험의작동/학습선택변화/품질관문/전체목표를구분한다.
