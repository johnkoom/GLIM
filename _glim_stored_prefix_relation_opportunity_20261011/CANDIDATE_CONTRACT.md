# 현재 단어의 다중 위치 관계와 전체 공동 확률 후보

상태: PREPARED_COMPONENT_CONTRACT_NOT_RUN. 자연 학습·GPU·새 자료·봉인 해제 계약이 아니다. 현 감사가 끝나도 자동 자연 실행하지 않는다.

## 우선 후보와 바뀐 실패 메커니즘

현재 단어의 마지막 최대4개 관측 글자와 다음 출력 후보의 같은 C/V/T 필드가 같은지12개 관계를 읽는다. 현재 prefix가 pure-Han인 경우만 사용한다. source의 위치와 필드 타입은 제공하지만 값은 원문 관측에서 얻는다. 학습할 것은 입력 glyph별 벡터나 독립 필드 head가 아니라12개 관계의 공유 스칼라 계수다. 일치가 불리하면 음수 계수를 허용한다.

가장 가까운 B68은 c1/output bit의 관계와 고정 mate pair 내부 질량 보존, B58/B52는 제공 output Fork 공유, B114는 마지막 glyph의 종성별 joint pooling, B142는 두 마지막 glyph의 C19 반응이다. 이번은 현재 단어의 여러 위치와 모든 출력 C/V/T의 관계를 공동 부모 위에서 전체 정규화한다. 고정 mate pair 밖의 질량도 이동하고 비한글/종료도 같은 전체 분포의 정규화에 포함된다. B69의 고정 mate 범위 기회 상한을 글림 전체에 확대하지 않으며, 그 닫힌 예측 경로를 수리하는 후보가 아니다. 이 일반 log-linear 관계 모델이나 확률식 자체의 첫 발명은 주장하지 않는다.

현재 문서쌍 정렬 prototype의 공급된 동일 길이/최저편집/문서단위 대응과 달리, 관측 중인 단어의 현재 prefix가 관계 입력 단위다. 현재 정답이나 미래 완성 단어의 역할을 입력에 주지 않는다. 자연 접두부 집계의 약한 일치 참조는 동기일 뿐12개 관계 중 하나를 골라 이득 증거로 사용하지 않는다.

## 상태와 확률

`phi[d,f](h,y)=1{y가Han이고 source[-d]의 f필드 = y의 f필드}`.

`Q(y|h)=R(y|h)*exp(sum(theta[d,f]*phi[d,f](h,y)))/Z(h)`.

R는 동결된 완성 글자의 공동 부모이며 모든 Unicode scalar/종료에 양수 지원을 갖는다. prefix가 비활성이면 phi=0으로 R에 복귀한다. 초기 theta=0이며 kernel 검사에서는 고정 nonzero값도 사용한다. source1~4글자보다 먼 관계·단어간 의미 역할은 아직 없다.

State는 관측 prefix의 typed 필드와 theta12, 부모의 lexical state다. Write는 관측 후 prefix/lexical state 이동과 관측 전 전체 loss의 gradient 누적이다. 정확 arbitrary segment Compose는 주장하지 않는다. Read는 전체 공동 정규화다. Credit의 gradient는 `E_Q[phi]-phi(관측y)`다. LegalOutput은 기존 코덱의11,172음절과 비한글/종료다. 원래 Han총질량을 보존하지 않으며 변경은 전체 원문 품질로 판정해야 한다.

## 글림 역할과 실행 경로

canonical 코드워드의 C/V/T 부분 필드를 직접 읽어 반복 위치의 값 관계를 공유한다. source4개가 각 필드에 제공하는 서로 다른 값은 최대4개다. 각 필드는 그4값과 나머지 값의 최대5분할이고 joint cell은 최대125개다. 셀의 cardinality 곱은 합법 음절 개수 계산이며 확률 독립 가정이 아니다.

R가 공통 background+관측 원자 extra인 어댑터 형태이면, 셀질량은 background×합법 cardinality+해당 셀 extra의 합이다. 각 셀의 score가 일정하므로125개 이하 joint cell로 Z와 gradient expectation을 계산할 수 있다. 원자 extra를 입력 셀에 배치하는 비용과 부모 view 구성 비용을 반드시 포함한다. 필드 주변확률 곱으로 셀질량을 대신하지 않는다. within-cell 원래 joint odds는 남고 cell 사이의 질량은 변한다.

같은 연산을 자모와 정수로도 실행할 수 있다. 이 압축 정규화가 GLIM58 고유 속도 우위라는 주장과 다르다. native/JAMO/정수의 부모·컴파일·셀구성·변환·저장·재로딩·조회·임시공간을 같은 계산으로 비교해야 한다.

## 다음 작은 kernel 검증

CPU 자식1회30초/256MiB, 원래 코덱·동결 부모1개, 부모 학습0. source는 합법 ordinal에서 (C,V,T)=(j,j,j),j=0..3으로 만든 고정4glyph와 빈 source다. 이 인공 source는 새 말뭉치가 아니다. theta는 zero·교대부호·모든양수·모든음수의 고정4벡터이며 tuning0이다. 자연 raw document/모델 적합/GPU0, artifact8MiB/log2MiB, 상한/오류뒤 자동 재시도0. 실행 전에 코드·입력을 별도 START에 동결한다.

강한 대조는 동일 R와theta를 사용한 전체11172음절 직접 열거 및 독립 Unicode relation 계산이다. 검사는 sparse cell Z/전체 확률/gradient가 직접 열거와1e-12이내 일치, 전체질량1, 양수 지원, theta0/빈source에서R복귀, 비한글/종료 정규화, within-cell odds와 cross-cell 변화, cell≤125와 합법 cardinality11172다. finite-difference gradient도 고정 epsilon으로 확인한다. θ를 학습했다거나 자연 성능을 증명한 것으로 세지 않는다.

성공하면 자연 기회/강한 고정 구조 공유 R 비교/문서별 관측 전 학습 계약 준비로 이동한다. 실패면 IMPLEMENTATION_MISMATCH 또는 해당 실제 연산의 NO_GAIN_IN_SCOPE로 닫는다. kernel 통과만으로 자연 실행하지 않는다. 실제 자연 학습에서는 집계에서 사라진 문서 ID/시점을 원시 승인 범위 안에서 복원해야 하며, 관계를 고른 같은 집계의 점수를 재현 증거로 쓸 수 없다.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 목표는 동일 자료·장비·총예산의 Transformer 초과로 유지한다.
