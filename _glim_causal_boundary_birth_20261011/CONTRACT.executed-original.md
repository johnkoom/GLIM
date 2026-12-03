# 과거 원문만으로 경계 규칙 탄생

이전 turn은 자동 경계 대안 발견·전체 posterior 구현·독립 검산을 완료했으므로 PROGRESS다. 후보 discovery가 TRAIN전체를 미리 읽는 학습내 실행이었다는 경계를 이번에 분리한다. 새로운 품질 후보나 자연어 승인으로 바꾸지 않는다.

기존 노출 BOUNDARY_WITNESS의3원문만 사용한다. doc1/2를 읽는 동안 predictor는 uniform이고 두 번째EOS관측 뒤에만 발견기를 호출한다. 그때 읽는 입력은 이미완료된두원문뿐이다. 발견기/결속/분포연산은 이전 검산된 AST함수만 재사용하고 원본모듈은 import하지 않는다. DSL·변수길이·후보상한은 유지한다. 새birth에서기존BASEprior1/2, 발견패턴총prior1/2를균등배분한다. 과거doc1/2우도를새패턴에소급해주지않는다. doc3전bank/prior를저장동결한뒤prefix예측→관측→posterior갱신만한다. doc3뒤추가birth0이다.

변경 State/Write는 정답전 과거완료문서와 birth clock이다. parser/출력은 기존일반반복문법이며 내부field효과없다. 기대 LM연결은관계가현재정답이전에관측된증거에서만탄생하도록하는인과경계다. 이것만으로원문관계성능이나혁신성이생기지않는다.

독립 대조는 doc3를입력API에미리전달하지않는것, 새패턴의과거소급Credit0, doc3의예측trace가독립Unicode원문파서의확률/갱신과같음, doc3첫source글자를고정다른합법음절로바꾼counterfactual에서탄생bank/prior동일함이다. counterfactual은인과구현검사이며새평가자료/품질변형아니다. 기존3문서가이미노출됐으므로doc3점수는미노출성능이아니다.

CPUchild1회20초/128MiB,artifact8MiB/로그2MiB,두경계표현중TOKEN만독립실행(native정확동치는기존결과재사용),fit数値최적화0,발견1회/최대64패턴,반사실1회,추가문서/자연/GPU0. 코드/입력hash START동결,cap/오류후자동재실행0. 성공하면causal birth실행경계를보존하고작은COPY문법의직접확대는보류한다. 실패면IMPLEMENTATION_MISMATCH로종료한다. 작성/보고/watcher공간/전력미측정.

①100%(4/4),②83%(5/6),③~⑥0%대기. 자연관계발견·동결전체원문이득·미노출단어군/문서재현은남았다.

