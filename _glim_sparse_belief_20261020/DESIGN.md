# 희소 posterior로 실제 관계 조회를 줄이는 후보

상시 GOAL의 두 번째 원리다. 이전 선택적관계갱신 캠페인은 종료됐고 그K/tau/bit를수리하지않는다. 이 후보는 학습된29source모델을동결하고추론중작은posterior질량을버려후속route조회자체를줄이는근사실행이다. source는GLIM종성28값+NONE이고학습된Read/Write·전체합법출력·강한부모를보존한다. 새의미관계학습이나native독점원리라고하지않는다.

EXACT_ACTIVE는정확히0인상태만생략한다. PRUNE는관측전support로예측→Bayes posterior→현재관측source Write→질량절단순서다. epsilon=.001을결과전에고정한다. posterior질량큰순으로최소집합을골라합이전체의.999이상이되게하고버린뒤재정규화한다. 동률은공통semantic source번호가작은순서다. NONE도다른상태와동일하게취급하며최소1상태는남는다. 비한글은모든route가부모와같고Write가없으므로추가절단하지않는다.

DENSE29와EXACT_ACTIVE둘다대조에둔다. DENSE는전체row캐시와벡터연산,EXACT_ACTIVE와PRUNE는활성route별캐시를제공받는다. 세codec에동일한상태의미·gate정보·pruning·캐시·입력/저장최적화를적용한다. 비교는가장빠른정확전체파이프라인대조다. 준비·입력변환·모델변환/저장/재로딩·전체예측의비용을포함하고과거θ학습비용과추론비용을섞지않는다.

기존NATIVE_FIELD317계수와JAMO_SPARSE367계수의강한128문서동결모델을각각쓴다. Parent주소와출력통계를직접code로변환하고hotpath에Unicode왕복이없게한다. Native58/packed자모15/정수14는같은모델함수와같은pruning을받으며native고유기여는별도판정이다. 모델을재학습하지않고기존score의분모/원문을그대로재현하는FULL정확성관문부터통과해야한다.

전략레드팀은lazy-slot정확joint갱신·RADIX·정적count행삭제GRB·denseattractor GRBE와다른메커니즘으로분류하고직접검증을권고했다. 일반적인근사belief가지치기이지역사상새알고리즘이라고하지않는다. epsilon=.001은BPC악화.002를보장하지않는다. state(.999,.001),emission(1e-6,1)의작은상태를지우면한사건에서약9.97bit악화할수있다. 과거작은질량이미래에커질수있고누적근사오차가있으므로정확보존주장금지다.

현재belief.py는작성단계다. 아직import/합성검산/자연실행/성능판정이없다. 다음은기존모델변환·전체확률·FULL재현·동일절단dense참조·정답전순서검산과통합case/감독/감사를완성하는것이다. 자연실행전사전계약·강한대조·전체비용·누적상한을고정한다. 개발품질허용악화.002와전체추론비용20%감소를함께판별하고양성이어도미노출확인/재현전상시GOAL을완료하지않는다.
