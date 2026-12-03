# B124 문서 제외 조건부 빈도로 비트 조건 성장

2026-10-07 실행 전 작은 CPU 자연 예측 진단. 활성 GLIM 기본 GOAL 유지. B122 중단 상태·부분 predicate를 복원하거나 주입하지 않는다. B123의 검산된 packed 읽기 원리를 쓰지만 FIELD_CSR는 채택하지 않는다.

## LM 역할과 가설

native 문맥 bit가 여러 문서의 다음 글자 관계를 공유하면 글자별 의미 embedding 없이 출력 장부를 개선할 여지가 있다. 이번 가설은 자기 문서를 포함한 빈도에서 잘 맞는 조건보다 **그 문서의 조건부 출력 빈도를 뺀 점수에서도 잘 맞는 조건**을 성장시키는 것이다. 이 기준으로 고른2root의 양쪽0/1을 확장하고, 단일 비트 ROOT기준선과 별도 문서의 CONF에서 확인한다.

가장 가까운 B26/B111도 직접 우도 선택을 했다. B99는 문서 제외 부모로 호출 선택을 학습했고 작은 대조 양성에도 강한 품질 관문은 실패했다. B122는 PROP 훈련 내 점수·root한쪽만 확장하다 시간 중단됐고 품질 결론이 없다. B123은 필드 공유보다 직접 packed읽기가 고정 합성 전체비용에서 유리함을 검산했다. 이번은 문서 제외 branch-count Credit·양쪽 성장·실행기 변경이 함께 있는 새 가설이며 어느 한 변화의 단독 인과나 최초 우도/Boolean 발명이라고 하지 않는다. 옛 cap·beam·벌점을 높여 같은 중단 실행을 반복하는 것이 아니다.

## 고정 입력과 출력

B119의 PROP6(0,9,13,24,28,32)와 CONF7(38,49,53,69,80,84,88), A13/20694원문기호. B13/24040는 이미 노출된 개발 문서이며 모델 동결 뒤에만 새 상태와 예측을 만든다. 원래 파일에는 A/B가 함께 있으나 학습기에는 PROP/CONF만 전달한다. 보호 자료·독립 최종평가·새corpus없음.

PROP 부모는 B119 PROPOSE_PARENT, 최종A 부모는 B114 PARENT 동결본으로 새 부모fit0. 부모R는 PROP 전체를 이미 학습했다. **문서 제외하는 것은 branch의한글조건부count뿐이며 R는제외하지않는다. 완전OOF·부모와 독립인 문서검증이라고 부르지 않는다.** CONF는 PROP 부모/count와 분리된 기존7문서다. 개발 반복 노출 한계는 유지한다.

합법 출력은 한글 C→V|C→T|CV count·tau64·양수R·.5혼합을 상속한다. 비한글·경계·EOS는R. 최근 두 한글과 원문 부모 이력을 유지하며 source는 TRUE/SHUFFLE11901/JAMO/TOKEN의 기존표현이다. output count주소는 exact 빈도 위치이며 의미 embedding이 아니다.

## Credit과 탐색

PROP 중 과거 두 한글과 현재 한글이 있는 사건만 조건점수에 기여한다. 그외 기호는 조건 유무의 차이가0이다. 두 frame를 분리된 정수배열로 준비하고 uint64 mask/equality로 source조건을 직접 읽는다. source가58bit면각frame uint64,15/14bit면uint16에 담되 mask연산은 정확 uint64다. 조건을116bit한개uint64로 자르지 않는다.

모든source bit의value1단일분할을 PROP 양쪽지원16이상일 때 ROOT bank에 보존한다. 단일분할의value0은 가지이름 교환과 같아 중복 제안하지 않는다. 조건별PROP문서×branch×완성목표joint count를집계한다. 각훈련사건을 점수낼 때 globalbranchcount에서 그 사건문서의branchcount를 뺀다. 같은R에서 C→V|C→T|CV 공동확률을 계산하고, 역시 문서 제외count를 쓴 SHARED 대비전체log2이득을합한다.

점수를소수7자리반올림한뒤높은점수·mask/value순으로2root를고른다. PROP에서분할이같거나일관된보수인root는beam에서만한개로합친다. CONF를중복제거에쓰지않는다. 지원가능root가부족하면있는수만확장한다. 음수점수root도상위순위면확장한다. root의훈련내원래점수도별도로기록하고순위차를확인하되훈련내beam으로두번째모델을학습하지않는다.

선택root의value0/1양쪽에미사용bit의value0/1을AND로붙인다. 각후보도PROP양쪽지원16을적용하고문법중복을제거한다. 전체ROOT와확장후보의합집합이GROW다. 후보는한cube최대2literal. XOR/OR·더깊은조건·단독이득이작은모든쌍의전역최적성은보장하지않는다.

제안시도상한width w마다w+8(w−1): TRUE/SHUFFLE1036씩,JAMO262,TOKEN244,합2578. 지원실패와중복시도도기록한다. 원시점수·지원을kind별로끝나는즉시파일에보존해중단하더라도완료단계근거를잃지않게한다. 후보별densecount는재사용·반납하며모두누적저장하지않는다. CONF확인·A재집계·감사는시도상한과별도전체자식비용이다.

## 선택과 판정

ROOT/GROW bank별CONF전체원문손실이득을기록한다. supportPROP/CONF각두branch16이상,이득>설명길이+log2(bank후보수+1),7문서중4문서양수면채택가능. 설명길이=3+sum(2+literal수*(ceil(log2(source폭))+1)),source폭=두frame전체폭. 휴리스틱벌점이며실제bytes나유의확률증명이아니다. score반올림7자리최대·predicate순동률. bank별벌점크기가다르다는것을보존한다.

선택후A전체count를재집계해각kind모델을기록하고,모든모델완성후MODEL_FREEZE를저장한다. 이후에만B13상태/예측을만든다. 강한동결R/FIXED/SUPPORT/SHARED/B119_JAMO와TRUE/SHUF/JAMO/TOKEN각ROOT/GROW8개를대조한다. GROW_TRUE가나머지모든대조보다전체BPC.002이상좋고문서재표집2000회seed12402최강대조대비95%구간하한>0이면LIMITED_DEVELOPMENT_GAIN,그외NO_GAIN_IN_DOC_EXCLUDED_GROWTH_SCOPE. ROOT와같으면새성장성과가아니다. 알려진JAMO조건회수만으로새독립성과라고하지않는다.

State는두글자코드·원문이력·선택cube·두출력장부. Write는비음수정수count. Compose는동결조건의문서빈도합과cube내AND. Read는packedmask/equality. Credit은문서제외branchcount점수와CONF채택. LegalOutput은양수정규화체인. 역할발견·통합GLIM완성·전체비용우위는이번주장이아니다.

## 자원과 감사

스레드1 CPU본30초·감사30초·실패포함자식누적60초,256MiB,산출물64MiB. GPU·유료·teacher·봉인해제·새부모fit0. 한도후재시작·탐색폭/벌점/root/seed수리없음. 일반구현오류는근거를보존하고남은같은예산에서만수정한다.

독립audit는core/learner를import하지않는다. 기존B117UnicodeR참조를재사용하며새Boolean배열·문서별독립집계로문서제외점수·전체성장trace·CONFbank·선택을재생한다. Counter로선택A장부·전체B예측·합법dense질량·관문·저장포맷을검산한다. 기존프로젝트전체를새로독립감사한것은아니다. 문서자기count가제거되는합성상충fixture도실행한다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성. 부품검산·실행번호를목표달성으로바꾸지않는다.
