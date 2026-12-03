# 원문 경계 대안의 birth와 전체 prefix Credit

이전 turn은 전체 raw Credit만으로 경계가 식별되지 않는 기존 반례를 새로 검산했으므로 PROGRESS다. 이번은 진단자가 두 경계를 제공하는 단계를 넘어 원문에서 대안을 실제로 만드는 부품이다.9/19 단일 SequenceMatcher 발견기의 재실행·seed/K/threshold 수리가 아니다. 변화는 단일 정렬 경계 확정→반복 substring의 경계 대안 생성과 posterior 유지다. Bayesian symbolic inference 자체의 독창성은 주장하지 않는다.

LM 기대효과는 관측에서 경계가 구분되지 않는 동안 오판을 확정하지 않고 미래 prefix에 다른 규칙 가능성을 남기는 것이다. 현재 known witness는 경계 정답을 확정할 자료가 없으며 새 관측을 수집하지 않는다.

입력은 기존 BOUNDARY_WITNESS의TRAIN3문서와 사후prompt, 기존 CODEC다. fit API에는3개원문만 전달한다. 문장 경계·이름·답 위치·정답 역할·두 가설·literal목록은 전달하지 않는다. 프로그램 언어는 L(a) V(0) L(b) V(0) L(c)이며 한 반복 변수, 변수 길이1~6과 문서 경계는 제공한다. 첫 문서에서 모든 길이1~6의 비중첩 반복 substring 쌍을 열거하고 전체TRAIN3문서에 정확히 맞으며 결속값2종이상인 패턴을 남긴다. 최대64패턴 초과는 중단한다. 첫 문서를 seed로 하는 편향과 제한된 DSL을 명시한다. 모든 대안 동등 prior와 uniformBASE를 함께 둔다.

State는 패턴과 likelihood weight, 원문prefix와 현재 결속이다. Write는 각 관측 문자/EOS 이후 weight를 정확 Bayes 갱신한다. Compose는 literal+반복변수의 연결이고 의미 사건의 합성은 아니다. Read는 prefix에서 가능한 모든 길이1~6 결속과 suffix prefix를 비교하며 가능한 다음 문자들을 균등 합산한다. Credit은 전체 입력·출력·공백·구두점·EOS prefix 우도다. LegalOutput은 전체 Unicode scalar+EOS uniform과 활성 sparse-next의.5/.5로 정규화된다. 비활성이면BASE다. discovery에TRAIN전체를 썼으므로 같은TRAIN의 posterior는 독립 성능이 아니다.

TRUE canonical58과 TOKEN코드에서 독립 discovery/Credit을 수행한다. code의 equality만 사용하는 범용부품이며 내부field효과·canonical독점성·품질/속도승리를 주장하지 않는다. 자연어로 돌아오려면 반복된 원문틀 밖의 후보생성/비복사 관계 및GLIM부분필드의 구체역할과 whole raw전이계약이 필요하다.

관문: raw3문서에서 좁은/넓은경계가 모두 자동생성되고 서로 다른규칙으로 보존됨, 전체TRAIN에서 두weight가 같음,예측후갱신,별도literal 전개 검산과전체분포정규화,TRUE/TOKEN치환동치,동결후기존prompt에서각규칙의 활성차이와혼합불확실성보고다. 사후prompt의점수로prior/후보를바꾸지않는다. 답정확도·새문서이득으로쓰지않는다.

CPUchild1회20초,working set128MiB,artifact8MiB/로그결과2MiB,최대64패턴/64결속,2표현각1discovery,수치최적화0회. cap/오류후자동재실행0. 코드/입력hash를START에동결한다. 작성·보고·watcher공간·전력미측정.

통과시경계대안birth+posterior부품보존,기존3문장의경계가식별됐다는주장금지. 실패시IMPLEMENTATION_MISMATCH/INPUT_UNSUPPORTED/INCONCLUSIVE로종료한다. 자연어·GPU·봉인해제승인으로확대하지않는다. ①100%(4/4),②83%(5/6),③~⑥0%대기다.

