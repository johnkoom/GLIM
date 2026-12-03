# 완료 원문 비교와 전체 관측 전 Credit의 연결

이전 정렬 묶음은 길이가 다른 원문의 동률 대응·상이한 예측을 검증했으므로 PROGRESS다. 이번은 같은 정렬 사례를 추가하지 않고 실제 순차 학습 API를 만든다. glim-experiment의 작은 CPU 통합 부품 진단이며 자연 LM 실행은 아니다.

고정 입력은 기존 실행에 노출된 세 문자열 ['가 나.','기 니니.','구 누니.']다. 문자와 종료를 순서대로 전달한다. 예측 API는 다음 정답을 받지 않는다. 완료 API에서만 현재까지 완료된 원문과 과거 저장 원문을 모두 비교한다. manual pair/역할표/미래 문서를 발견기에 주지 않는다. reservoir최대4문서, 비교쌍최대6, 각 쌍최저 정렬64, bank최대16이다. 상한 도달 뒤 후보를 결과에 맞춰 잘라 재실행하지 않는다.

기존 canonical 코덱·필드 발견/공동 Read·최저 정렬 함수를 재사용한다. 짧은 원문 쪽이 전부 대응된 정렬만 규칙으로 컴파일할 수 있으며 나머지는 unsupported로 기록한다. 짧은/긴 투영 branch를 각각 expert로 등록하고 중복을 제거한다. 새 expert에 birth prior를 균등 배분하므로 길이/정렬의 사전 가중치는 직전 paired model과 같지 않다. 변수 역할은 관측 벡터로 발견하지만 문서 경계·필드 타입·비용·투영 언어는 제공한다. 비교쌍을 모두 검사하는 유한 reservoir이므로 자연 관계 선택을 해결한 것은 아니다.

새 State는 기본 분포 count와 관계 은행·각 branch의 지속 신뢰, 완료 reservoir이다. Write는 문자 관측 후 count 갱신, 문서 종료 후 과거 원문 비교/중복 제거/birth다. Compose/LegalOutput은 기존 필드 결속과 합법 글자·literal·종료다. Read는 각 branch의 공동 부모 조건화이며 prefix에서 어긋난 branch는 기본 분포로 복귀한다. prefix evidence에 따른 branch 신뢰는 매 문자 갱신한다. 모든 bank branch를 호출하므로 효율적 호출 색인을 배웠다고 하지 않는다.

기본 분포 R(y)=(M*n_y+1)/(M*(N+1)), M=1112065로 Unicode scalar/종료에 양수 지원을 둔다. 공동 Han 부모는 R의 같은 글자 질량과 비례한다. 살아 있는 각 관계 branch의 예측은 (R+G)/2, 불일치 branch는 R이다. 기본 expert도 별도로 남긴다. 전체 q는 expert 가중 합이며 관측 전 생성한 분포로 계산한다. 관측 후 weight'=weight*p_y/q로 정확 갱신한다. 새 branch 총 prior는 현재 기본 expert 가중치의1/2를 나눠 받는다. 과거 적중 소급Credit0이다. 이 고정 prior/혼합 자체는 발명이 아니며 강한 lexical R 대조도 아니다.

대조는 같은 정보를 쓰는 독립 JAMO 순차 실행과, 같은 discovery에서 반복 변수 결속만 제거한 실행 및 별도 R-only 점수다. 모델 자유도·저장량이 완전히 같은 독립 자연 구조 대조로 표현하지 않는다. 입력·기준·계수·주모델을 결과로 고르지 않는다. 성공 문턱은 미래 입력 없는 bank birth, 양수 전체 원문 예측, branch/전체 정규화, 문자·종료 모두 Credit갱신, 소급credit0, native/JAMO 전체 trace동치, 별도 누적 likelihood로 expert posterior 재구성이 일치함이다. 합성 점수 우위는 성공 조건이 아니다.

LM 로드맵: 원문 과거 사례 자동 비교 → 필드 관계 bank → prefix 증거와 전체 관측 전 오차로 신뢰 갱신 → 강한 자연 R·구조 제거·미노출 전체 원문 → 총비용/통합/Transformer. 이번 통과 후 순차 prototype을 보존한다. 동일 fixture의 작은 혼합/prior 수리는 종료한다. 다음은 실제 자연 실행 전, 이미 저장된 과거 자연 결과에서 이 투영 문법과 비교 범위가 유효 관계를 포함할 근거 및 strong R 어댑터를 점검하는 준비다. 새 자연 학습이나 자료 승인으로 승격하지 않는다.

계보는 9/19 raw variable learner, B76/B91의 제공 역할·투영, B111 신규 joint지원, B132/B142 조건표, 최근 causal birth와 필드 정렬이다. 바뀐 점은 설계자가 미리 고른 문서쌍 대신 완료 reservoir 비교가 birth를 호출하고, 새 bank가 이후 문자·종료의 관측 전 전체 Credit에 실제 연결되는 것이다. universal grammar/anti-unification 봉인 및 B141은 실행하지 않는다.

CPU 자식1회30초/256MiB, 데이터3문서17문자·종료, 3arm·최대18비교쌍(arm합)·bank각16·optimizer0, artifact8MiB/log2MiB. 코드·계약·기존core/정렬source/코덱 hash동결, 자동 재시도0, GPU/자연/새 말뭉치/외부모델0. 준비·보고·전력 미측정.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 자연 이득·새 단어군/문서 재현은 남는다.
