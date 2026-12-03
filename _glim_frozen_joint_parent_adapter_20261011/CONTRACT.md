# 저장된 공동 부모 분포의 관계 은행 연결

직전 causal relation bank는 원문 비교/birth/전체 Credit의 실제 실행 증거를 남겼으므로 PROGRESS다. 이번은 단순 문자 count 부모에서 이미 동결된 B114 PARENT의 강한 계층 lexical R를 읽는 어댑터로 이동한다. 기본 GOAL과 닫힌 결과는 유지한다.

읽는 자연 근거는 저장된 B76 RESULT, B91 FROZEN_DESCRIPTION, B114 MODEL_FREEZE/PARENT다. 자연 원문/TRAIN_ROWS/EVAL을 읽거나 부모를 재학습하지 않는다. PARENT는 과거 FIT_A13 자연 통계를 담은 모델이며 synthetic query에만 사용한다. 저장 모델 추론 어댑터 검사이지 새 자연 품질 실험이 아니다.

PARENT/코덱은 당시 MODEL_FREEZE hash와 같아야 한다. B111의 state key/advance/scalar 함수를 AST로 읽고 필요한 함수만 실행한다. 전체 과거 모듈이나 run/audit/fit을 import/실행하지 않는다. 기존 encoder는 코덱 lookup shim으로 대체한다. 현재 adapter는 같은 count·층 순서·alpha를 정확 Fraction의 sparse background+extra로 계산한다. 필드 주변확률을 독립 곱하지 않으며 joint Han 확률을 reader에 전달한다. 새로운 조건표/alpha/혼합/규칙 언어는 만들거나 조정하지 않는다.

대조: 빈 상태 및 고정 문자열 '가 나. 구 '를 관측한 합성 상태 두 개에서 11172합법 Han+공백/마침표/Ω/종료의 R확률을 당시 scalar 함수와 비교한다. Float reference와 정확 유리수의 차이<1e-12, M*background+sum(extra)=1, Han합 및 전수 확률 양수를 검사한다. 부모 count의 N합과 변환 키를 검증한다. 원시 자연 자료 재구성은 이번 범위가 아니다.

FrozenParentBank는 이전 Bank의 완료 reservoir/정렬/birth를 재사용하고 예측만 frozen R로 바꾼다. R state는 실제 관측 후 advance하며 종료 뒤 문서 상태를 초기화한다. R count는 불변이다. 사용 입력은 이전 노출 세 합성 문자열 ['가 나.','기 니니.','구 누니.']뿐이다. native/JAMO 두 arm의17행씩 전체 Credit/분포 정규화/누적우도 posterior/미래 입력 없는 API/소급 Credit0을 검사한다. 셋째 문서 전 snapshot을 보존한다. R-only와 bank 점수는 출력하되 성공 문턱으로 삼지 않는다.

State/Compose/LegalOutput은 이전 계약이며 변경은 Read의 공동 부모 API와 관측 후 lexical state advance다. Credit은 기존 관측 전 branch 전체 확률로 정확 갱신한다. 부모 분포를 완성 글자의 공동 질량으로 조건화하므로 그 필터 내부의 상대 질량은 보존한다. 전체 Han/비한글 질량이 R와 같다는 뜻은 아니다. 분포 재구성·변환·준비·임시공간은 이번 WATCH 안에 포함되지만 원래 부모 학습·전체 LM/전력 비용은 미측정이다.

LM연결은 강한 문자/어절 문맥 R의 joint residual + 필드 관계 bank → 전체 예측 Credit → 실제 자연 관계 기회/동결/미노출 문서 → 총비용/통합/Transformer다. 이전 B76 적격0과 B91의 제공 역할/부족한 인과 지원을 이번 부모 연결로 해결했다고 하지 않는다. B114 broad field pooling 양성을 full-document pair 문법의 지원 증거로 바꾸지 않는다. 성공 후 adapter를 보존하지만 자연 우선 후보 채택은 별도 판단이다. 같은 합성 부모/혼합 보정은 후속으로 삼지 않는다.

CPU1회30초/256MiB, parent1개·상태2·전수 Han22344/추가scalar8·합성3문서×2arm34행, 탐색은 기존 arm별3쌍/branch16/정렬64·optimizer0, artifact8MiB/log2MiB. 코드/기존 부품/모델 hash START동결, 자동 재시도0, GPU/새 자연 데이터/자연 품질 평가/외부 pretrained0. 상한/불일치 뒤 자동 재실행0.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 준비·보고·전력은 미측정이다.
