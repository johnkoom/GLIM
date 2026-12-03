# 분리 관계 register: 부품과 합성 학습 한 판

활성 GOAL의 작은 CPU 부품·합성 학습 진단이다. 새 source의 Read/통계 제외/부모 보존을 검산하고, 별도 memory 전이 선택이 기존 한 상태의 phase 지름길을 피하는지 확인한다. 기존 자연 실험·ALERGIA·B141·GPU·새 자연 원문·외부 모델은 실행하지 않는다. 기존 잠금과 실패 기록을 보존한다.

## LM 목표와 변경

기대 LM 장점은 즉시 예측에 쓰는 상태와 오래된 관계 상태의 학습 경쟁을 분리하는 것이다. GLIM 역할은 LAST 선택 비트를 embedding 없이 두 WordClock의 전이 조건으로 쓰는 것이다. 이번 합성 parity 규칙은 native 조건을 사용하도록 만든 과제이며 고유 GLIM 구조 이득은 검증하지 않는다.

로드맵은 `첫 프로그램 동결 → 추가 지속δ 선택 → 강한 평활·시계·최근문맥 대조 → 자연 원문 동결 이득 → 새 입력 재현 → 구조/총비용 → Transformer`다. 이번은 부품과 추가δ 학습까지만 확인한다. 전체 품질 관문이나 부모 역할 반례가 실패하면 이 한 추가register 범위를 닫고 K/register/seed/벌점을 늘리지 않는다.

## 입력·부모 출처

bank/core/features/learner는 닫힌 _glim_factored_relation_register_candidate_20261009의 최종 source를 복사한다. 기존 CODEC와 _glim_word_clock_learning_diagnostic_20261009의 TRAIN_ROWS/FROZEN_MODELS/RESULT/FREEZE/diagnostic.py를 동결 hash로 읽는다. 학습4문서1796기호는 이미 본 합성 개발 자료다. 첫 프로그램은 그 판에서 실제 학습한 REC bit1/table3이며 count는 그 FROZEN_MODELS의 값이다. 이번에는 첫 프로그램의 fit0회다. 매 bank.fit의 첫 count가 그 부모와 같은지 검증한다.

첫 상태는 위치 phase이고 의미 역할 label이 아니다. 중간 상태나 정답δ를 추가 학습기에 주입하지 않는다. 부품 검사만 수동 표10 등 명시된 descriptor를 쓸 수 있다. 그 결과를 학습 성공으로 세지 않는다. 최초 부모·자료·MODEL hash를 START와 PARENT_PROVENANCE에 기록한다.

시험 문서는 n4/5/6/7의 균등 binary 입력 episode다. 과제 생성식은 기존 고정 generate를 그대로 재사용한다. n5/7은 이미 점수를 본 개발 자료이며 n4/6도 알려진 규칙의 역할 alias 진단이다. 독립 자연 문서·미노출 단어군·일반화 승리로 세지 않는다. 모델을 파일로 동결한 후 row를 생성한다. target C반전 장면도 같은 동결 모델로 채점한다. 장면당4996기호 이내다.

## 부품 검산

독립 Unicode 파서는 현재 정답 이전의 완성 어절을 만들고 native58 LAST 조건으로 사건을 재구성한다. 생산 WordClock이나 encoded row를 정답으로 사용하지 않는다. 첫count·조건부count·문서별 제외·전체 NLL을 대조한다. 수동 NONE/CONST/COPY/표10의 Credit4회, count refit4회다. model·doc·descriptor 불변을 확인한다.

NONE의 원래 첫 모델과 exact복귀, 빈 child/local count 복귀, CONST=COPY, prior 비중β², 전체한글11172개+analytic비한글/EOS mass를 실제 first l2×manual memory m2에서 확인한다. source에 현재 encoded y가 있어도 state는 정답 전이어야 한다. refit의 잘못된 부모count/target rowscope는 거절해야 한다. 일치하는aggregate count만으로 자료출처를 증명하지 않는다. MATCHED_JAMO는 선택된 bit조건을 decode해서 같은 동결 프로그램/count를 재생하며 확률 차이≤1e-12를 요구한다.

오차는 count정확동치, 확률≤1e-12, NLL≤1e-9bits, 정규화mass≤1e-12다. 전체모든입력열의 전수검증이라고 하지 않는다. 모든비한글확률이같은 단순 부모의 analyticmass를 사용한다.

## 학습·대조·문턱

REC/ONE/TWO/inputblind memory를 독립 선택한다. 최대 Credit는770+98+770+17=1655회, fit4회다. 부모의 첫δ·count를 후보마다 바꾸지 않는다. inputblind16표는δ(q,0)=δ(q,1)이다. BASE/NONE, 동일계층CONST, 첫상태COPY, SOURCE/CONTEXT/PAIR와 같은부모 정적조건표, 동결REC추가프로그램 ONE/TWO절단을 대조한다. PAIR의8칸 joint출력은 더 큰용량이며 강한대조로 인정한다. 추가memoryfit후refit4,CONST/COPY2,fixed절단2=8회이며BASE는부품NONE를그대로쓴다. 정적집계3회다.

주 gate는 n4/5/6/7 네문서 각각에서 REC가 모든 대조 중최선보다 최소.002BPC와 target.1bits/개 개선하는 것이다. 원문·공백·x·EOS를 모두 포함한다. odd만좋고even이실패하면 전체 gate를 통과하지 못한다. 같은prefix target반전에서REC target손실이독립TWO보다.05bits/개 나빠지는지 제한적 관계방향 신호로 별도기록한다. 신호만양성이면LIMITED_SIGNAL이며자연어READY로올리지않는다. 전체macro자료나일부문서만골라통과로바꾸지않는다.

기존 단일상태 원문 모델은첫BASE이며 sourcefit를재개하지않는다. 자료와부모는같고changedRead/4결합상태의효과는직접분리되지않는다. NONE/CONST/COPY/시계/최근문맥비교로허위관계주장을배제할조건을둔다. 문턱과입력수·seed·smoothing64·register2개는사후수정하지않는다.

## 실행 예산과 종료

자식45초·감시포함총60초·부모+자식sampled working set128MiB·library thread1·log2MiB·전체산출물64MiB·각1회다. 부품/선택/채점/독립감사 모두자식예산안이다.0.05초샘플이라순간최고치상한증명은아니다. 실제CPU사용시간은미측정이고경과시간을기록한다. source작성·레드팀·보고시간도미측정이다. 전체LM비용·전력비교가아니다.

START가있으면새실행하지않는다. child종료직후시간·log한도, hash확인후total한도, artifact한도를확인한다. 중단/예외경로도WATCH에남기고child를정리한다. cap·source변경·수치불일치면중단하고보존한다. 자동재실행없다. 부품이틀리면이번학습결과를품질실패로해석하지않는다. 소스일반수정은별도기록과남은원래예산이필요하다.
