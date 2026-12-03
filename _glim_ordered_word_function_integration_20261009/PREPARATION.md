# 순서 어절 함수 후보: 출력 대조·부모 연결 준비

상태: IMPLEMENTED_OUTPUT_ADAPTER_UNEXECUTED_NOT_READY.

이 작업은 기존 후보 소스를 새 폴더에 복사해 연결부를 구현한 준비다. 원래 candidate 폴더의 CLOSURE는 보존한다. 새 자연어 학습·검산·코퍼스 파싱은 실행하지 않는다. 이번 정적 검사는 AST/compile과 지정 파일 해시만 한다. 정적 검사 상한은 CPU wall10초, 출력1MiB다. 최대 메모리는 계측하지 않으며 자연 학습 자원 계약은 아직 없다.

## 목표와 로드맵

기대 LM 장점은 입력 비트가 흐를 때 짧은 정수 어절 함수를 만들고, 본 적 없는 어절 주소에도 같은 문맥 작용을 공유하는 것이다. 전체 어절을 주소로 외우는 SOURCE_FULL보다 적은 저장·조회 비용으로 예측 이득을 유지할 수 있는지가 질문이다. 이는 기대이며 측정 사실이 아니다.

현재 연결은 글자 비트→어절 함수→두 어절 작용→C 출력 확률→문서 제외 출력 Credit이다. 글자 비트는 첫·둘째 좌표로 Boolean 함수의 두 출력값을 직접 정한다. 입력 embedding은 없다. 출력 logit 계수와 확률은 실수다. 실수를 쓰지 않는 LM이라는 주장은 하지 않는다.

기존 재귀 전이는144개 첫 수정 모두 미채택으로 끝났다. 이번 순서 후보는 기록·경계 보존·두 어절 Read를 완성된 묶음으로 고른다. B26 OR 요약이나 B87 첫·끝 glyph 조건을 새 이름으로 재실행하는 것이 아니다. 이 후보도 유한상태 함수 계열이며 새 대수·GLIM 전용 원리를 주장하지 않는다.

완료된 두 어절 함수는 각2비트다. source가 상수 함수이면 older 영향은 사라진다. 모든 어절 함수는 마지막 상수 함수와 이후 NOT 개수의 홀짝으로 환원된다. 일반적인 어절 순서·의미를 보존한다는 주장은 틀리다. 실제 관계 작용 집단과 LAST/OR/XOR/길이 홀짝으로 퇴화한 범위를 나중에 별도로 측정해야 한다.

## ADDITIVE 대조

같은 두 한글 어절 함수가 모두 유효한 원문 위치만 새 C head를 사용한다. 다른 위치는 ROOT 확률을 그대로 쓴다. VALID_CONST의 전역 C19 counts와 부모 C19 prior를 tau64로 섞은 분포가 공통 기준이다. 전역 count는 head 학습 대상 문서만으로 만든다.

`pbase(C)=(count(C)+64*prior(C))/(N+64)`

`p(C)=softmax(log pbase(C)+bias(C)+source_effect(source,C)+context_effect(older,C))`

source와 context 사이 상호작용 계수는 없다. 기준 class3 효과와 C18 logit 효과를0으로 고정한다. 다른 모든 additive logit을 나타낼 수 있는 reference gauge다. 공유 intercept18개·source54개·context54개, 합126개다. 네 source class와 네 context class를 조건표로 치환하는 입력 embedding이 아니라, 정수 상태에서 선택하는 출력 확률 계수다.

출력은 기존과 같은 `.5 R(y)+.5 R(Han)*p(C)*p(V|C)*p(T|CV)`다. 계수를 모두0으로 두면 같은 population과 같은 count의 VALID_CONST와 일치한다. ROOT는 더 넓은 위치의 count를 쓰므로 VALID_CONST와 동일하지 않을 수 있다.

기울기는 C 분류 손실이 아닌 원문 mixture 음의 로그 확률에 맞춘다. structured branch의 posterior responsibility를 r이라 하면 logit 기울기는 `r*(p(C)-onehot(C))`다. 목적함수는 nats이며 결과 보고는 bits로 변환한다.

학습은 L-BFGS-B 단일0 초기값, theta당[-12,12], ridge=0.001 nats L2, 최대160iterations·220function calls·line search20이다. 이는 실행 시간 보장이 아니므로 향후 watchdog 총상한 안에서만 실행한다. ridge·bound·반복수는 결과를 보고 바꾸지 않는다. SciPy success와 목적함수 비악화에 더해 경계 고려 projected gradient 최대값이1e-5 nats 이하이어야 control_complete=true다. FTOL 성공만으로 충분히 최적화됐다고 판단하지 않는다. mixture 목적함수는 비볼록이므로 이 조건도 전역 최적해를 증명하지 않는다. 실패 fold가 하나라도 있으면 향후 runner가 상호작용 판정을 실제 차단해야 한다. 합성보다126개 계수의 자유도가 크다는 점도 비용·용량에 보고해야 한다.

prepared credit는 선택된 descriptor별로 평가 문서를 제외한 head를 각각 학습한다. 출력 count/계수만 제외된다. descriptor shortlist와 후보 선택은 PROP에 노출되어 있다. 다른 학습 row의 lexical parent에도 해당 평가 문서가 포함될 수 있다. 따라서 독립 OOF라고 부르지 않는다. ADDITIVE 전체 후보의 독립 선택·총 fit 예산·baseline 대비 채택 정책은 아직 없다. 고정 주후보의 사후 ADDITIVE 한 판만으로 전체 additive 계열을 이겼다고 주장하지 않는다.

## 부모 출처

| 단계 | 고정 부모 | 확인할 동일성 |
|---|---|---|
| PROP | B128 PARENT_EXCLUDE_doc.json | CREDIT_PRIORS.excluded와 metadata·스칼라·C vector |
| CONF | B119 PROPOSE_PARENT.json | CREDIT_PRIORS.confirm와 metadata·스칼라·C vector |
| A·B | B114 PARENT.json | 기존 full-A 원문 부모 |

CONF 부모의 출처는 B128/run.py6행에서 확인했다. CONF에 B114 full-A 부모를 쓰면 평가 문서가 이미 학습된 부모가 되므로 잘못된 연결이다. 새로운 parent fit은 구현하지 않았다.

C19 prior는 예측 전 상태만 입력으로 받아 B114의 같은 layer recurrence로 계산한다. 현재 정답 글자는 vector 계산 함수의 인자가 아니다. 실제 정답 C에서 기존 스칼라C/H와 일치하는지, Han mass와 합1인지 확인하는 assert를 준비했다. 아직 이 assert는 실행하지 않았다.

입력·공백·비한글·EOS 처리와 출력 outside eligibility는 기존 ROOT를 따른다. 코퍼스 NPZ 컨테이너에는 A/B 모두 있다. 선택 문서 텍스트만 형성하더라도 B bytes를 전혀 읽지 않았다고 주장하지 않는다. B 문서와 features 형성은 향후 model freeze 뒤에 해야 한다.

## 검사와 남은 조건

independent_output_checks.py는 별도 scalar objective로126좌표 finite difference, zero-head identity, abstract C19 Han mass를 검산하도록 준비했다. 본 검산은 미실행이다. 전체11172한글/비한글/EOS 분포·부모 독립 구현·자연어 credit을 검증한 코드가 아니다.

남은 것은 전체 control의 선택·채택 정책, 입력 codec 검사, scalar 원문 audit, collapse 진단, PROP→CONF→A→B freeze 순서, TRUE/JAMO/SHUFFLE 독립 선택, 총 후보/fit/time/memory 예산, 단일 실행 runner/watchdog와 새로운 자연어 실행 승인이다. pool/source/words 통계는 외부 caller에서 넘어온다. CONF에는 PROP 통계, B에는 동결된 A 통계만 쓰도록 runner가 출처·해시를 검증해야 한다. adapter 두 파일만으로 이 외부 통계의 누수 없음을 보장하지 않는다. 새 자연어 실행의 구체적인 계약·AUTHORIZATION·LOCK·RESULT는 없다.

강한 대조와 감사가 완료된 뒤에만 후보를 고정하고 새로운 문서군에서 이득을 검사한다. ①100%(4/4),②83%(5/6),③·④·⑤·⑥0% 대기다. 준비 완료도는 단계② 성능 증거가 아니다.
