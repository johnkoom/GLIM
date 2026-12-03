# B115 관측 전 접두부 지원량으로 공유 사용량 학습

전체 GOAL 계속 요청의 작은 CPU 진단이다. 직전 턴은 방법 검토만으로 no progress였고 이번은 실행 가능한 선택 학습을 검사한다. LM 장점은 어휘 증거가 부족할 때 구조 관측을 재사용하고 어휘 증거가 충분할 때 공유 손해를 줄이는 것이다. 지원량이 이를 예측한다는 가설은 아직 미확인이다.

로드맵: B114 현재 글자 JONG 공유 공동출력 → 관측 전 지원량에 따른 사용량 학습 → 문서 전이 → 새 독립 문서 → 총비용 → 통합·확대 → 동일 조건 Transformer 비교. 이번 후보로 전체 목표를 축소하지 않는다.

B114 chain 정의·tau64·JONG 조건·활성·R prior를 고정하되 각 fold의 R/S/support count는 해당 검사 문서 없이 다시 만든다. S는 혼합 전 구조분포다. R은 B111 Unicode 원문 과거 문자/접두부/최근 단어 장부이며 학습 embedding은 없다. Q(y|h)=(1-g(h))R(y|h)+g(h)S(y|h). 비활성/비한글/EOS S=R, 한글 모든11172출력 양수·Han총질량 보존. gate는 정답이나 출력후보와 무관하게 같은 h에서 한 값이다.

State는 이미 관측한 문자/현재prefix/최근2완료단어와 각 학습문서의 R·JONG 공유·정확prefix 지원량 장부다. Write는 관측후 R/chain 통계 증가와 현재 prefix 방문 횟수 증가다. support는 active 위치의 정확prefix 방문수이며 다음정답 종류를 조건으로 세지 않는다. native prefix는 글자마다 canonical58/비한글 원문 주소로 보존한다. Compose는 동일주소 count덧셈이며 gate파라미터 합성주장은 없다. Read는 R/S와 해당prefix 지원량, 사전지원구간0/1~3/4~15/16+의 g를 얻는다. Credit은 문서제외 확률의 전체 로그손실로 g를 변경한다. LegalOutput은 R/S 양수 공동분포의 혼합이며 EOS 불변이다.

R, FIXED(g=.5), GLOBAL(하나의g), SUPPORT(4개g)를 비교한다. GLOBAL/SUPPORT는 같은 내부 문서제외 행과 같은 로그우도다. 구간별 scalar convex mixture loss를 양끝 derivative 검사와64회 이분법으로 최소화한다. 빈구간 또는 전확률동일구간은 같은학습행의 GLOBAL 복귀다. GLOBAL 목적도 평평하면 g=.5로 고정한다. 비활성/비한글/EOS의 R=S 행은 부동소수점 혼합잔차 없이 정확히 R을 반환한다. 벌점·seed탐색·입력추가·지원구간변경·gate폭확대 없다. 전체원문 모든기호/경계/비한글/EOS를 분모에 포함한다.

입력 B71 TRAIN_ROWS.npz doc/y, glim_encoder.py, 읽기전용 B111 R부품과 B114 chain부품. A13={0,9,13,24,28,32,38,49,53,69,80,84,88},20694기호. 외부3fold는 sorted A ids를 round-robin으로 분할, 각 외부 학습ids도 sorted round-robin3으로 내부fold. 내부fit는 해당 outer 검사문서와 inner 검사문서 모두 제외. 이 내부 확률로 g를 적합한뒤 외부 학습ids 전체의 R/S/support로 외부 검사문서를 예측한다. 전체A 외부3fold base예측을 최종gate 적합에 재사용하되 그 행에서 최종gate 점수를 독립 성능으로 발표하지 않는다.

최종은 A전용 full R/S/support와 최종gate/codec를 freeze한뒤 기존노출 B13={2,11,22,26,30,34,47,51,55,78,82,86,90},24040기호 단회개발채점. B는 새독립최종이 아니다. A도 과거 노출자료여서 nested 점수를 완전히새자료에대한 확정 신뢰도로 세지 않는다. 마지막 독립문서 관문은 이번입력밖이다. 정답완성word 신규성은 gate/채택에 사용하지 않는다. 보호EVAL/B93/CAL/TEST/HOLDOUT/GPU/teacher/외부모델/새corpus/유료/봉인해제0.

선택관문은 nested A와 frozen B 각각 SUPPORT가 R/FIXED/GLOBAL 모두 .002BPC이상 좋고13문서재표집2000회seed11502, 매회 최강대조를고른95%bit이득구간 하한>0. 두 범위를 따로 보고 둘다 통과해야 이번 선택 후보를 채택한다. 실패하면 이 지원량과 선택기 범위 실패이며 모든 선택신호나 GLIM 전체 반증아니다. B114 전역 개발양성은 보존하되 보편성으로 승격하지 않는다. 조건별g가 GLOBAL을 이겨도 자동관계발견/58고유품질/새수학/장거리결속/Transformer승리로 세지 않는다. TRUE/JAMO 동치는 B114의 범위이며 이번은 선택기 효과 비교다.

감사는 별도 Unicode count/state/field/chain 구현으로 모든13학습부모의 raw 통계 hash, 내부·외부·B 관측확률/지원량/구간/전체문서점수/관문을 대조한다. 별도 scalar 미분 최소화와 endpoint/KKT/빈구간 복귀를 검사한다. 사전 외부fold당 최초active history1개에서11172전한글질량·양수·비한글/EOS 불변을 확인한다. 11172 native codec 왕복과모델freeze·입력LOCK 불변확인. 주작성자의별도구현감사와 기존단일레드팀읽기검토를 구분한다.

MAIN30초+AUDIT30초 누적60초,CPU1thread256MiB,각JSON64MiB. 실패포함WATCH 누적,상한도달시자동재시작/증액/부분이어fit0. 모든fold 적합·전확률·동결·채점·감사를 과금하고 준비compile/검토/보고벽시계는별도. wholeLM 시간·저장·전력우위는 미측정이다. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%·전체GOAL활성.

검토 보강: 재표집구간은 동결된 문서 예측의 bootstrap이며 학습 재실행·fold 변동 불확실성을 포함하지 않는다. 내부OOF→외부refit→전체Arefit의 지원량 이동까지 포함한 절차를 검사하고 B를보고보정하지 않는다. 이번은 S사용선택의비교이며 STATIC/DIRECT에같은gate절차를붙인전체부품최강비교가 아니다.
