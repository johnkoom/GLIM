# B127 근거 있는 부분 관계만 기록하는 장부

2026-10-07. 활성 기본 GOAL 유지. B126은 진척이며 초성 경로 CONF 양성·희귀 지원 실패와 자동 채택 실패를 분리했다. 이번은 완료된 B126 경로를 재선택하거나 지원16을 낮추는 수리가 아니다. 새 PROP 학습에서 집합을 합치고 제거하는 상태 수정과 CONF의 집합별 기록을 검증한다. 새 GPU·자료·teacher·유료0.

LM 이점 가설: canonical 종성 부분주소로 다음 출력의 한 단계 관계를 기록할 때, 근거 없는 관계가 일부 존재해도 공통 장부로 복귀시키고 근거 있는 관계만 남기면 전체 관계법칙을 버리지 않을 수 있다. 입력주소→부분 관계 count→합법 글자 확률→향후 통합·전체비용·Transformer 동일예산 비교의 첫 연결 진단이다.

## 계보와 변경

B115는 prefix support4구간의 고정 R/S 혼합계수 학습이다. B64/B66은 제공된 필드관계의 Boolean 조건과 G/H/N 보정·문서제외 선택이다. CFOR는 고정 이전 자모의 C/V/T count조건화다. B125/B126은 배타적 source 장부 집합 합치기와 전체 분할 CONF 채택이다. 이번은 정확한 최종 Q를 이용해 source 집합 자체를 MERGE 또는 DROP하고, CONF에서 집합마다 근거를 확인해 일부만 기록한다. 공유·가지치기의 최초 발명·모든 과거 비중복·native 고유품질을 주장하지 않는다.

설명비용 변화와 DROP 효과를 구분하기 위해 같은 목적함수의 MERGE_ONLY와 MERGE_DROP을 독립 적합한다. 각 경로의 WHOLE 채택과 PARTIAL 기록도 별도 대조로 배포한다. 이2×2 대조는 삭제와 부분 기록의 범위별 차이를 보여주며 B126 대비 단독 원인 전체를 자동 증명하지 않는다.

## 고정 데이터·출력

B126와 동일 PROP6/10668, CONF7/10026, A13/20694, 반복 노출 개발 B13/24040. 동결 PROP·A 부모 R, 새 부모fit0. PROP branch와 pooled count만 문서 제외, R와 관측source alphabet은 미제외. 완전 OOF·독립 최종평가 아님. 기존 B116 노출 문서 재사용 없음.

TRUE native58 low23 종성 길이+payload부분주소→28정확주소, JAMO rawUnicode ordinal, SHUFFLE 기존11901 치환 뒤 같은 부분주소. 종류3×출력C/V/T3×학습2을 각각 독립 학습한다. 입력 활성·주소·공통 glyph count·C19/V399/T11172 충분통계·tau64·Q=.5R+.5Hanmass×pC×pV×pT·미관측source pooled·빈prefix prior·배포전체빈그룹 pooled는 B126 계약과 같다. 출력 인덱스는native가역field, 의미embedding 없음. 비한글/EOS/과거2한글미충족은R. 예측 field/source membership은 target 전 동결하며 C/CV prefix는 조건부 확률 좌표다.

## State·Write·Compose·Read·Credit·LegalOutput

State=하나의 출력field와 배타적 종성membership 집합·집합별stagecount·공통glyph count. Write=선택된source주소/target가역field 정수count. DROP된 source도 공통 장부에는 기록된다. Compose=같은집합의 count합; 서로다르게학습된분할의 exact합성은 보장 안 함. Read=남은집합stage,미기록source는공통stage;다른2stage공통. Credit=최종Q 문서제외우도−주소기술길이와 CONF집합별근거. LegalOutput=정규화된3조건부확률과양수R;기록source별분포가달라도 합법Han질량보존.

selector 기술길이는 빈모델0, 나머지7+28K비트다. field2비트/K5비트/28membership비트×K를 실제byte로pack한다. 저장bytes는ceil((7+28K)/8), NONE도 header7비트1byte다. pooled 기준에 추가하는 설명벌점은 NONE0이며 이것은 완전한 countpayload MDL이나 통계유의성 증명이 아니다. countpayload·공통장부·부모·codec·부분주소lookup·임시공간은 별도회계이며 selector만 작은 것을 전체비용우위라고 부르지 않는다.

PROP는 관측source 각singleton으로 시작한다. MERGE는 최종Q raw loggain+28을 Credit으로 쓰며 DROP은 그source사건을 공통stage로 바꾼 raw loggain+28이다. 마지막DROP은7비트고정헤더도제거하므로+35다. 최고Credit소수7자리>0,동률MERGE먼저·작은maskpair. raw gain cache만재사용하고 마지막DROP 절약액은현재K로계산한다. pooled두stage/R/tau불변이고 각source집합사건이배타적이라 영향없는gain불변. field간cache공유없음. 탐욕국소최적이며 전역최적보장없다.

MERGE_DROP field당≤729pair+55DROP=784제안/28action, MERGE_ONLY≤729pair/27action. source3×field3전체≤13617제안. 빈데이터는NONE. 모든PROP경로·제안·action·rawscore·기술길이·penalizedscore·fallback주소를보존한다. B126 학습path를읽지않는다.

## CONF 기록과 대조

각source/학습mode별 PROP경로의 nonempty(field,partition)와NONE이 pathbank다. 같은mode의 unique(field,mask)집합이 nodebank다. 각node의 CONF 최종Q gain은 동일공통분포에대한 그집합사건의이득이며 다른집합의존없음. 지원PROP/CONF각16이상,7문서중4양수, gain>28+log2(nodebank수+1)이면PARTIAL에서기록할수있다. 이는 새 선택학습이며 CONF자체의양성은독립검증아니다.

PARTIAL 후보는 한PROP분할안에서 통과node만남기고 나머지를공통stage로돌린다. 다른경로의node합치기금지. WHOLE 후보는같은원래분할전체를남긴다. 각후보는 최종남은groups의 PROP/CONF각16·전체CONF4/7양수·sumgain>description+log2(pathbank수+1)을 만족해야한다. WHOLE에는개별node벌점을추가하지않고전체조건만적용한다. PARTIAL에는개별조건과전체조건둘다적용한다. NONE설명0/탐색벌점은유지한다. 각선택기최고gain−penalty/소수7자리/fieldC,V,T순·group순동률로선택한다. 이고정휴리스틱의다중선택을p값으로해석하지않는다. 지원값이나seed결과수리없음.

각source의 M_WHOLE/M_PARTIAL/D_WHOLE/D_PARTIAL12모델을A재집계·기능reload·공통poolhash·모델동결뒤B구성한다. source통계의A재집계는가능하나집합선택은동결한다. B126의19개전체사전대조를읽기재사용한다. 주모델D_PARTIAL_TRUE는22열,동치JAMO30열을제외한모든대조보다.002BPC이상좋고 문서bootstrap2000회seed12701 최강이득95%하한>0일때 LIMITED_SPARSE_RELATION_WRITE_GAIN,아니면NO_GAIN_IN_SPARSE_RELATION_WRITE_SCOPE. 자동관계채택여부와 이최강품질관문·개발양성·부품저장량을각각보고한다. 새compression관문·사후C선택·기각된분할B예측추가없음.

## 실행·독립감사·종료

CPU1thread main30초/audit30초/실패포함누적60초,256MiB,64MiB. 새부모fit/새자료/GPU/유료0. 관련source/계약/모델/옛closure잠금뒤각1회. 시간cap뒤재개·seed/지원/벌점수리없음. 승인범위내구현오류는원본보존·남은예산으로만정확성수리가능. 준비·보고·레드팀벽시계/전력/wholeLM비교미측정.

감사는신규core를import하지않고Unicode/Counter·np.unique·다른문서직접합으로두mode의9경로각각/모든pair,DROP,action,CONFnode/path,새12모델확률,denseHan질량,selector실제packing/padding,targetblind,shard합,TRUE/JAMO를확인한다. 안정2집합·무관계pooled·활성0합성대조,마지막DROP+35산술확인. 영향없는cache는action마다한쌍재계산이며전체cache매번전수주장없음. 옛19대조는B126감사계보/hash재사용.

①100%(4/4),②83%(5/6체크리스트),③~⑥0%대기,최종0%GOAL활성. 신규관계역할·독립일반화·native고유성·TF초과를이번좁은진단으로승격하지않는다.
