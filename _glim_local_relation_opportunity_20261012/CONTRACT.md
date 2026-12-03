# 국소 관계의 기존 A13 입력 기회 관문 — 승인 대기

질문: 임의 완료 문서쌍 대신 완료된 두 whitespace chunk를 비교할 때, 여러 문서에서 다시 등장하는 내부 필드 변수 제약이 이 문법으로 발견되는가. 품질 실험 이전의 입력 기회 검사다. 과거 B76의 32프로그램/적격0과 B91의 제공 역할 증거는 이 국소 원문쌍 문법의 지원을 증명하지 않는다.

입력: 기존 노출 TRAIN_ROWS.npz hash6e2d3d4eee6113afc12bc756a5811d3ea2d68f765dee2190d464d2791d7e543f. A IDs0,9,13,24,28,32,38,49,53,69,80,84,88만 선택/문자 해석한다. 20694기호. 압축 NPZ 배열은 공통 파일에 포함돼 읽힐 수 있으나 B행 내용은 선택·해석·채점하지 않는다. 기존 자료이고 새 독립 평가가 아니다.

고정 비교: 문서 ID 오름차순, 완료된 두 whitespace chunk, 같은 문서 비교 제외, 한글 run+정확 비한글 literal skeleton, 길이 차이/최근성으로 최대8과거 사례. 부모/전체 확률 채점0, optimizer0. typed 최소 비용 정렬의 최적 대안64를 재사용. 각 최대32문자. oversized chunk는 카운트 후 제외하며 양옆 chunk를 연결하지 않는다. 이것은 기존 lifecycle의 cap 중단과 다르므로 gate가 종료돼도 자연 predictor ready라고 하지 않는다.

양성 문턱: 같은 compiled pattern에서 동일 타입 필드 변수의 두 위치 이상 재등장 및 서로 다른 A문서3개 이상의 관측 지원. 이는 독립 전이/정답 이전 예측 개선이 아니라 후보 언어의 기회 조건이다. 두 원문을 anti-unify해 만들어진 관계의 자기 설명력을 일반화로 세지 않는다. TOKEN/순열과 예측 이득 비교는 후속 계약에 필요하며 이번에는 품질이나 GLIM 고유 우위를 판단하지 않는다.

CPU child1, wall60초, 최대 working set256MiB, artifact16MiB, reservoir256, 비교4096, pattern4096, 경로64. 단일 설정, seed/길이/문턱 탐색0, 자동재시작0. cap이면INCONCLUSIVE, 원시 자료 보존. B/EVAL 채점·새자료·GPU·유료·봉인 해제0. 후보가 없으면 현재 국소화 문법 종료. 있으면 후속 관측 전 관계 적용 기회와 강한 R/FIXED 및 공정한 구조대조를 가진 품질 계약 준비. 관계 은행 규모 확대부터 하지 않는다.

START hash, PROGRESS, PATTERNS, RESULT, WATCH 및 원본을 보존한다. 실행 승인 명령: python watch.py --approved-fit-gate. 승인없으면 raw read0/자식0. 정적 파싱만 완료됐고 아직 자연 discovery는 실행하지 않았다.

단계①100%(4/4), ②83%(5/6), ③~⑥0%·대기. 성공해도 단계② 완료나 Transformer 승리로 승격하지 않는다.
