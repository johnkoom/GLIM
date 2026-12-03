# B46 후보: source와 현재질의를 함께 읽는 공유 보정계수

2026-10-01. **부품 실행 완료: PASS_COMPONENT / 독립 AUDIT PASS.** [B46 결과](GLIM_source_query_공유계수_B46_CPU결과_2026-10-01.md). 아래 예정/미실행 문장은 실행 전 기록이며 최신 부품 상태는 결과와 동결 CONTRACT를 우선한다. B45에 조건부source방향반전이있다는제한적자연관측이있고, B44는현재constant-source 계수의cost미달을인증했다. 둘의공간차이를실행가능한부품으로검사할후보다. 자연반전을이후보가설명한다고미리가정하지않는다.

## LM에서 노리는 이점

`past GLIM frame + current queryprefix frame → bit 관계검사 → 문맥이바뀌면동일계수의작용방향이바뀜 → exactu마다계수를저장하지않고관계공유 → 전체원문품질/총비용 개선`. 같은output만합치는것이아니라관측전조건에따라같은규칙의output분포를바꾸는실행이다. 실제임시배열·조회·codec 비용을줄였다는주장은별도측정전에는하지않는다.

## 실행할 규칙의 정의

source는과거A/B의ordered packedword FIRST/LAST/INNER2 frame, query는현재u의FIRST/LAST frame이다. encoder58bits와length/경계를보존한다. 미존재sourceframe 또는비한글/범위밖질의는0신호로parent에복귀한다. 비어있는u는알려진어절경계상태(length0,packed0)이며 queryframe의bit값0으로명시한다. 이0을한글글자라고취급하지않는다. B45에empty-prefix와진행중prefix의반전이있으므로empty를무조건기권시켜그효과를삭제하지않는다. 미등록u에도frame을encode해같은검사를실행하며 u전체값ID를학습계수주소로쓰지않는다.

후보 하나는 `(source 역할·frame, query frame, bit index, outputFork)`다. 우선같은좌표bit의맞음/다름을검사한다. s,z가두bit이면 `phi=+1 if s==z else -1`;실행은packed XOR와shift/mask로한다. outputFork logit보정은`theta_j=v_j*phi`다. 네입력조합의보정값은θ00=θ11=+v,θ01=θ10=−v이므로 prefix별자유계수보다강한제약을갖는다. 이맞음/다름이자연관계의방향을예측한다는것은아직가설이며,다른좌표쌍이나의미역할을임의로추가하지않는다.

State는변환전의bit word/frame/경계와관계별통계;Write는동일고정parent에서G_j+=phi*(t_j-b_j),H_j+=phi²*b_j*(1-b_j);Credit는v_j=clip(G_j/(H_j+1),±1)와별도SELECT 정확전체분포gain/cost로rule을선택한다. Compose는고정부모·같은규칙의G/H/지원count가산이며 +1prior는합성후한번적용한다. parent가온라인으로변하는임의chunk 합성은미주장이다. Read는같은target 경로에있는합법Fork의원래부모conditional b에대한logratio합;LegalOutput은기존11172syllable codec/바깥질량을보존한다. 상태를learnedtoken-vector embedding으로치환하지않는다.

모델은각u별행을저장하지않고selected predicate+v_j만저장한다. 실제파라미터가줄더라도source/query주소·program flag·outputsubset·전체계수선택cost·색인·코덱·임시공간을전부계산한다. 자유4cell의강한비교도source-query조건주소를같이한번만내도록하여,반복주소과금만으로유리해보이게하지않는다. 모델타입선택flag도포함한다.

## 먼저 검증할 CPU부품

제공된canonical source/query frame에서bit0/1이모두변하는합성law를사전에고정한다. no-interaction SOURCE_ONLY/QUERY_ONLY, NULL, 부모가이미설명하는law, strong XOR관계에서 source-only/query-only가놓치는반대작용을관계부호Credit가배우는지검사한다. source/query전체문자열은FIT/SELECT에서다르게구성하되rule의frame bit만공유한다. 이fixture는제공된관계필요조건이며발견/자연일반화가아니다.

same-predicate 자유4cell vs공유1계수의같은LL/parametercost를비교한다. 전체11172양수/정규화/바깥질량보존,zero계수·missing source/invalid query parent복귀·empty query의경계값처리,source만flip/query만flip시부호반전/둘다flip시불변,고정G/H Compose,root+childnested 경로합을독립stringbit/dense분포/직접scalar계산으로검산한다. primitive는기존부울XOR상호작용·계수묶기계보이며세계최초/GLIM고유발명이라고부르지않는다. 이를마친뒤만자연학습계약을정한다.

예정부품budget:main10초+독립audit10초,총30초실패포함·256MiB/thread1·FIT20000/SELECT8000 synthetic관측. 실행직전에정확predicate/frame/codec노드/비용식/종료조건과코드/입력hash를최종계약으로동결한다. 현재문서는실행완료나새자연학습허가가아니다. 일반적인승인된범위의CPU부품진단은goal활성범위에서구체계약후진행하며GPU/대규모/유료/봉인해제는별도범위다.

## 부품 통과 후 자연검증의 관문

원래RECENT/source/분할/pool/qualitygate를고정하고Source_ONLY,QUERY_ONLY,ROOT,CURRENT,TRUE,SHUFFLE,TOKEN,JAMO를해당주장에맞게동일rule/지원/예산으로비교한다. TRUE에서는source6frame×query2frame×58bit=696 조건, CURRENT는B3frame×2×58=348,JAMO는6×2×68=816의사전등록주소공간이된다. 미리각그룹변화·phi+/−지원gate를정하고source가상수여서query-only로붕괴한rule을관계양성으로세지않는다. 아직자연실행/기준변경없음.

불합격이면bitindex를무한히추가하거나contextprefix별파라미터표를증설하지않는다. signed한계와실제관측의사이에서필요한관계절차가무엇인지다시구분한다. 자연양성이있어도새미노출문서/단어군·전체원문·총비용/동정보자모대조를통과해야stage②완료와③로진입가능하다. ①100%,②83%,③~⑥0%대기,목표0%/goal활성유지.
