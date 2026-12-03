# B95 — 거리만 공유하는 TRAIN 관측 진단

LM 기대 이점: 동일 canonical 필드/조립 규칙의 학습 증거를 과거 거리마다 분리하지 않고 공유한다.
경로: TRAIN 관측 → 연산/template 공유 → 가변 지원 → 이후 target-blind Read/Credit → 자연 예측.

입력은 B94 RAW_BOOK 및 별도 INDEPENDENT_RAW_BOOK의 397 descriptor/472 프로그램 관측, 기존 B77 TRAIN 26문서/10382행이다. 새 discovery/fit/후보선택/EVAL 내용 읽기/품질평가/말뭉치/GPU/teacher/유료/봉인해제 없음. 원본 B91–B94의 조건/산출물 불변.

FIELD key는 (family,ap,bp,mask,전체template), SPLICE key는 (family,remove,take,전체template). descriptor의 a,b만 제외한다. 실제 a,b/원문 doc,pos/donor/target/copied/changes는 각 witness에 보존한다. source 범위/문법/FIRST·LAST/mask/remove/take/template는 변경하지 않는다.

각 그룹의 독립 지원은 고유 (doc,pos)이며 전체에서도 같은 사건의 target 불일치는 입력 오류다. donor>=2,target>=2,copied>=2,고유 사건>=2,복사 출력 절대좌표에 실제 가변 값이 있고 최소 한 값이 template baseline과 다른 그룹을 관측 가변 그룹으로 정의한다. 고유 문서>=2 여부와 template 소거(FIELD mask7·한 음절)/형식상 보존을 따로 보고한다. 전체 witness는 중복 제거하지 않고 보존하되 독립 표본으로 더하지 않는다. 서로 다른 operator/mask/위치/길이는 합치지 않는다.

사전 판정: 관측 가변 그룹>0이면 DISTANCE_FRAGMENTATION_OBSERVED_IN_SCOPE, 0이면 NO_VARIABLE_SUPPORT_AFTER_DISTANCE_POOLING_IN_SCOPE. 여러 문서의 형식상 보존 그룹 수를 별도로 공개한다. B94의 고정거리 그룹 0을 재현한다. 양성도 정답을 본 뒤 찾아낸 donor 증거이며 학습/인과/의미/관측전 선택/품질/GLIM 소유권 성공이 아니다. B91 eligible/shortlist 판정을 소급 변경하지 않는다.

독립 감사: 별도 장부를 flat 정렬 key로 재집계하고 Unicode 산술로 절대좌표를 따로 계산해 모든 그룹/변화/지원 수를 대조한다. 실제 TRAIN source와 모든 witness를 대조하고 기존 canonical 실행 및 별도 Unicode 조립이 실제 target와 일치하는지 확인한다. 합성 대조는 거리 분절 양성, 같은 사건 중복, 다른 mask/위치/길이 분리, 단일 문서 지원, template 소거/baseline 값 포함을 판별한다. 합성은 자연 지원으로 합산하지 않는다.

CPU child 누적 25초, main 15초/audit 10초, peak working/private/pagefile 각각 256MiB, library thread1, 실패 포함. 코드·입력·계약 hash를 실행 전 고정하고 watchdog으로 집행한다. 준비/문서/레드팀 비용은 이 child 실행시간과 분리한다. 처음 학습 단계이므로 새 통합 품질 비교를 여기서 주장하지 않는다.

양성이면 다음은 현재 history만 보고 donor/source를 고르는 State/Read/Credit 계약과 학습기로 연결한다. 음성이면 거리 분절 질문을 닫고 다른 관계 증거를 설계한다. 거리/mask별 기회량 감사를 계속 늘리지 않는다. 같은 B93 EVAL 재선택/재학습/재평가 없음.

①100%(4/4), ②83%(5/6) 구성 체크리스트, ③–⑥0%대기, 최종 목표0%; 원래 목표 유지.
