# B119 관측 상충에서 소수의 비트 조건을 제안하고 다른 문서로 확인

2026-10-07 실행 전 계약. 사용자의 중복검토 반영·GOAL 설정·연구 재개 요청 범위의 작은 CPU 개발 진단이다. 새 수학이나 GLIM 독점 알고리즘으로 주장하지 않는다. B118 미실행 초안과 과거 산출물은 보존한다.

## LM 이점과 순차 로드맵

기대 이점은 모든 단일·쌍 조건과 깊이2 트리를 열거하지 않고, 관측에 근거한 소수의 조건으로 여러 입력의 후속 통계를 공유하는 것이다. canonical 두 과거 한글 프레임의 정수 비트 → 관측 상충에서 조건 제안 → 다른 학습 문서의 실제 공동 손실로 채택 → 개발 전체 원문 예측 → 독립 이전/표현·총비용 검증 → 통합/확대 → Transformer 비교다. 이번은 단계②의 조건 출생 부품이며 장거리 의미 관계나 역할을 발견하는 검사가 아니다.

①100%(4/4), ②83%(5/6) 현재, ③통합 관계 알고리즘·④구조/연산 이점·⑤일반 예측/확장성·⑥Transformer 초과는 모두0%·대기. 최종 목표0%·활성. 체크리스트 비율을 알고리즘 성능으로 읽지 않는다.

## 가까운 계보와 실패를 바꾸는 범위

- BitFlow는 이미 미설명 정답 관측을 seed로 잡고 조건 mask를 학습했다. 조건을 배운다는 주장 자체는 새롭지 않다. 이번은 모든 bit/bit쌍 후보의 열거 대신 세 관측의 입력 차이에서 최대 두 조건을 직접 제안한다.
- Cycle300은 오류가 정확한 분리 증명도 predicate 공급원도 아니라고 지적했다. 여기서는 명시한 저차 Boolean 조건 언어를 제공하며, 오류를 조건 제안에만 사용한다. 다른 문서 확인 없이 강제 분리하지 않는다. 의미 상태 자생·exact refinement·일반 segment Compose 주장은 없다.
- B26/B87/B109~111은 조건 언어·위치 역할을 제공했고, B110은 큰 탐색으로 종료했다. 이번도 두 과거 프레임 위치와 bit/parity 연산은 제공한다. 다만 후보를 전부 열거하지 않고 제한된 witness에서 생성하며 별도 문서에서 확인한다. 깊이·seed 수리판이 아니다.
- B111의 유한 wholeword 출력 지원 문제를 피하려고, B114/CFOR/656에서 이미 있었던 C/V/T 조건부 count 출력과 양수 R prior를 재사용한다. 이 출력은 새 발명으로 세지 않는다. 동일성 출력 규칙이나 COPY/XOR 합성 학습의 양성을 다시 자연 성공으로 세지 않는다.
- HCPI의 고정 일곱 prefix family와 달리 조건의 비트 위치/값은 제안 문서에서 정해진다. 그래도 범용 조건 탐색이며 수천 이력 전체의 독창성 증명은 아니다.

## 입력과 고정 분할

기존 B71 TRAIN_ROWS의 A13 20,694기호와 이미 반복 노출된 B13 개발24,040기호만 사용한다. A 문서 정렬 앞6개는 PROPOSE={0,9,13,24,28,32}, 뒤7개는 CONFIRM={38,49,53,69,80,84,88}. 후보 출생·우선순위·부모 R·후속 count는 PROPOSE에서만 만든다. CONFIRM의 정답은 후보 우도 확인에만 사용하고 후보 재제안·seed·문턱 조정에는 쓰지 않는다. 확인 후 선택한 조건을 고정하고 A13 count와 원래 A13 R로 refit한 뒤 B13 개발을 채점한다. 새 독립 평가가 아니다.

부모 R의 동일 Uniform/U/c1/c2/u/RECENT 및 평활1/16/16/32/32, 구조 평활TAU64, R/구조 .5 혼합을 고정한다. PROPOSE용 R은 해당6문서만으로 따로 fit하여 CONFIRM 부모 누출을 막는다. 최종 R은 B114 동결 A13 부모를 읽는다. 최종 B114 FIXED와 B115 SUPPORT 저장 개발 확률은 강한 동결 대조로 읽고 원시 행 순서와 R 일치를 검사한다. B115의 nested 학습비용은 기존 계보이며 이번 후보의 동일 학습 프로토콜이라고 하지 않는다.

새 corpus/보호 EVAL/CALTEST/HOLDOUT/B116 원문·문서확률/GPU/외부모델·teacher/유료/과거 봉인 실행0.

## State / Read / Write / Credit / Compose / LegalOutput

State는 R의 원문 history와 문서에서 이미 관측한 최근 한글 두 글자를 순서대로 보존한다. 비한글은 R history에 그대로 남고 두 한글 프레임을 밀어내지는 않는다. 두 글자 사이 거리·의미 역할은 새로 학습하지 않는다. 두 프레임이 있으면 다음 Han 출력에서 활성화하므로 새 어절 첫 글자에도 적용 가능하다. 입력 x는 두 완성 canonical58 코드워드를 연결한116bit 정수다. OR로 두 글자를 합치지 않는다.

TRUE=canonical58, SHUFFLE=seed11901 가역 음절 순열 뒤 canonical58, JAMO=5/5/5bit C/V/T 필드, TOKEN=14bit 음절 ordinal. 표현별 제안기는 독립 실행한다. 같은 정보지만 같은 predicate 집합·빈도·검색 기회라는 주장은 없다. 표현별 실제 조건수와 비용을 보고한다.

조건 언어는 한 bit의 지정값 또는 두 bit의 parity 지정값이다. 입력값에 대한 `(x & mask).bit_count()%2 == value`로 Read한다. 최대 두 bit, 제공된 두 위치를 넘는 주소·단어 ID membership·embedding은 없다. 조건 없는 SHARED는 활성 사건을 전부 한 출력 장부로 공유한다. 조건이 채택되면 두 잎의 count 장부로 분리한다. 최대 조건 하나/두 잎으로 이번 질문을 한정한다.

ERROR 생성기는 PROPOSE의 활성 Han 사건에서 같은 출력 y의 서로 다른 문서 관측 p1,p2와 다른 출력의 관측 n을 witness로 제안한다. R의 실제 관측 손실로 witness 순서를 정한다. INPUT 생성기는 출력·R 손실을 전혀 보지 않고 입력값의 hash 순서에서 세 관측을 고른다. 두 생성기는 같은 4,096 witness/64 unique condition 상한을 사용한다.

d=p1 XOR p2, e=p1 XOR n. PROPOSE에서 변하는 비트만 허용한다. d=0/e=1 위치가 있으면 지정값 한 bit 조건을, d=1인 위치 중 e=0과e=1을 하나씩 고를 수 있으면 두 bit parity를 제안한다. 비트 선택은 witness 순번으로 회전하는 고정 순서다. 전체 bit쌍을 열거하지 않는다. 제안 조건은 반드시 p1,p2에는 같은 값이고 n에는 반대 값이어야 한다. 입력이 같은데 출력이 다른 경우 e=0이어서 이 witness만으로 분리하지 않는다.

각 후보는 PROPOSE에서 분기별 Han count를 fit하고 CONFIRM에서 모든 문자·EOS 공동 손실을 확인한다. 양쪽 잎의 PROPOSE/CONFIRM Han 지원 각각>=16, CONFIRM의 SHARED 대비 gain이 조건 설명비트 `2 + k*ceil(log2(2width))`와 `log2(후보수+1)` 합보다 크고, CONFIRM7문서 중4개 이상 gain>0이면 채택 가능하다. 점수는 gain−설명비트−검색벌점, 동률은 조건 tuple 순서다. 이 벌점은 휴리스틱이며 통계적 유의성·전체 모델 저장량을 보장하는 정리는 아니다. 제안과 확인에서 잎 지원이 같은 것은 아니다. 최선 채택도 없으면 SHARED를 유지하며 실패를 성공으로 바꾸지 않는다.

LegalOutput은 각 잎에서 B114와 같은 정규화 C/V/T chain과 R 조건 prior를 사용한다. Han 총질량은 R_Han, 비한글/EOS는 R 그대로이고 미관측 C/CV/전체 잎은 R fallback이다. 전체 Unicode scalar+EOS 지원을 유지한다. B13에서는 조건·count·신뢰 갱신0, 모델 freeze 후 동결 평가다. 현재 정답은 입력 x/분기 계산에 쓰지 않는다.

Compose는 선택한 조건을 고정한 뒤 count 덧셈만 exact다. 제안기/서로 다른 모델의 임의 segment 합성이나 adaptive 재분할의 exact 합성은 주장하지 않는다. PROPOSE witness/확인/refit에 필요한 원시 입력 배열·R 준비·재집계·모델·코덱·임시공간을 비용에 남긴다.

## 대조·관문·검산

R / B114 FIXED / B115 SUPPORT / SHARED / ERROR_TRUE / INPUT_TRUE / ERROR_SHUFFLE / ERROR_JAMO / ERROR_TOKEN의9개 모델을 전체 B13에서 평가한다. ERROR_TRUE는 R/FIXED/SUPPORT/SHARED/INPUT_TRUE/SHUFFLE/TOKEN보다 전체 BPC .002 이상 좋고,13문서2000회 seed11902 재표집의 매회 최강대조 대비 gain95% 하한>0이어야 primary PASS. JAMO는 별도 동정보 대조이며 이겨도 물리적 총비용 우위로 확대하지 않는다. 첫 글자·새 어절 시작 이득은 사후 층이며 gate 입력이 아니다.

원시 코드와 별도 Unicode/Counter 계산으로 PROPOSE 부모, 관측 전 두 프레임, witness 조건, 모든 CONFIRM 후보의 count/지원/손실/채택, 최종 A13 count/B13 확률·문서점수·CI·관문을 확인한다. 첫 활성 B history 두 곳에서 선택모델/SHARED 전체11172 Han 질량과 미관측 fallback을 검사한다. 상속 R의 전수 재감사를 새 독립 구현으로 꾸미지 않는다.

합성 검사는 두-bit 관계의 witness 제안, 동일 입력의 상충 출력에서 강제 분리 없음, parity/bit 조건의 직접 별도 읽기, 미관측 legal 출력 지원을 검사한다. 합성 양성은 자연 품질·고유성 성공으로 세지 않는다.

main30초+audit30초 누적60초 CPU1thread, peak working/private/commit256MiB. 후보64/4,096 witness,1조건/2잎, 입력44,734기호, JSON각64MiB/전체산출물64MiB. WATCH와 실패 전부 보존한다. cap 후 main 재시작·후보 확대·seed/벌점/마스크 수리0. 구현 오류만 남은 동일 예산에서 증거를 보존해 고칠 수 있다. 준비·보고 벽시계는 따로 기록하며 전체 LM 속도·전력 승리를 주장하지 않는다. 단일 연속 읽기전용 레드팀을 재사용한다.
