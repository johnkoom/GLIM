# JAMO와 강한 고정 기억 대조의 실행 준비

상태 PREPARED_NOT_RUN. 소스/정적검사만추가했다. 자연자료·import·조건준비·gradient·fit0이다. 종료자연판과완료부품검산은바꾸지않는다.

NATIVE/SHUFFLE/고정Write에는검산된compiled_credit를같이사용한다. CURRENT_WORD/LAST_HAN에는같은관측bit조건을재사용하여전체문서Read logit와정답점확률미분을일괄계산하는fixed_fast를준비했다. 선택source는target관측전과거에서만온다.127Read/190미사용Write계수와ridge는그대로이며미사용계수0의학습정책을유지한다.

독립JAMO에는별도jamo_fast를작성했다. GLIM의learner·compiled_credit·역방향실행기를import하거나호출하지않는다. 입력은이미Unicode산술로분해한초/중/종의19/21/28one-hot이다. 각관측의켜진성분3개와상태표시1개를고정4칸으로표현한다. Read는bias와과거2관측의최대9조건,Write는bias와현재/과거2관측의최대13조건을gather/sum한다. 비어있는칸은367번고정0sentinel을사용하며학습계수는여전히0~366의367개뿐이다.

JAMO자체29상태forward·전체문서reverse·계수누적을구현했다. 기존독립JAMO forward sensitivity와같은예측/목적/367미분인지별도검산해야한다. 일반역방향미분과조건재사용을양쪽에적용한것이며둘의연산속도가같음을가정하지않는다. JAMO367과NATIVE317의정보조건/용량차이도보존한다.

최적화 목적과 전체 문서 범위는 바꾸지 않는다. 고정0시작·ridge .001·16갱신·4선탐색정책은후속통합에서같게유지한다. 새GPU/새자료/외부모델은사용하지않는다. 전체자연부하의학습비용과품질은미측정이고이준비가80초병목해결증거는아니다.

다음검산은각원래대조와loss/전체gradient/첫갱신방향일치및준비포함비용이다. 고정fixture결과를전체LM구조우위로승격하지않는다. 원래자연판을자동재실행하지않는다. 현재①100%(4/4),②83%(5/6),③~⑥각0%·대기.
