# B-18 FIT 원문 사건–공식 SRL 정렬 · 실행 전 계약

2026-09-30 · ② 관계 발견의 입력/원인 분리 진단. [B-17](../GLIM_명시재등장_역할원천선택_B17a_B17b_B17c_CPU결과_2026-09-30.md)의 단순 술어·역할 선택이 장르 기준을 안정적으로 못 넘었다. 그 원인이 원문 S/O/마지막 어절 사건 주소의 오염인지 확인한다. 공식 SRL은 **평가 전용**이며 학습·후보 선택·teacher가 아니다.

## GLIM LM 이점과 인과 경로

GLIM 비트가 자연 문장의 관계를 작게 기록·공유·조회해 다음 글자 품질 또는 총비용에서 이기려면, 먼저 Write가 실제 술어와 서로 다른 논항에 연결된 사건을 충분히 잡아야 한다. 주소가 틀리면 어떤 비트 연산도 그 관계를 복구하지 못한다. 이 진단은 원문 사건과 SRL span의 정렬만 검사하며, 예측 품질·GLIM 고유성·전체 LM BPC를 주장하지 않는다. 정렬이 좋으면 Credit/Read를 새로 설계하고, 나쁘면 원문 사건 Write를 재설계한다.

## 고정 입력·정렬 규칙

- B-17a와 같은 국립국어원 다층 분석 ZIP 신문 `NXML2502512313.json`, 대화 `SXML2502512312.json`. B-10 HOLDOUT을 먼저 배제하고 B-12 FIT **524문서만** sentence.form 및 SRL annotation을 객체화한다. TUNE/EVAL/HOLDOUT 원문·개별 SRL/ZA는 저장·집계·출력하지 않는다. JSON 스트림 자체는 전체를 통과한다. 문서의 마지막 문장은 B-17의 다음 문장 과제 범위에서 제외한다.
- Raw 사건은 B-17a 그대로: 현재 문장 마지막 공백 어절의 끝 비한글 구두점을 제거한 순수 한글 길이≥2 술어 후보; 그 앞 어절에서 `은/는/이/가`, `을/를`로 끝나는 순수 한글의 마지막 주체/대상 후보를 각각 한 글자 조사 제거 후 길이≥2로 보유하고, 서로 달라야 한다. regex `\S+` 공백 경계의 원문 시작 offset과 구두점 제거 전후 끝 offset을 보존한다. FIT **3,718 raw 사건**을 재현하지 못하면 IMPLEMENTATION_MISMATCH다.
- SRL predicate/argument는 integer `begin/end`, `0≤begin<end≤len(sentence.form)`, `sentence.form[begin:end]==form`일 때만 유효 span이다. 유효하지 않은 표식은 따로 세고 정렬 성공에서 제외한다. raw 마지막 어절의 **시작 offset이 유효 SRL predicate.begin과 같으면** 주 predicate 정렬이다. predicate.end가 raw 원문 어절 끝 또는 구두점 제거 끝과 같으면 더 엄격한 끝 정렬도 별도로 센다. 같은 시작의 복수 SRL 항목은 하나의 술어 위치로 합치고 유효 argument를 집합으로 합친다. SRL 항목이 없으면 자동 거짓 판정하지 않는다.
- SRL predicate 정렬이 된 raw 사건에서 raw S/O 후보의 **구두점 제거 span**이 각각 그 술어의 유효 argument span 안에 전부 포함될 때 논항 정렬이다. 부분 겹침은 별도 수치로만 남긴다. S/O가 서로 다른 gold argument span에 들어가야 `both_distinct`다. 후보가 매칭하는 `AGT`, `THM` 및 기타 label의 분포를 둘 다 기록하되, `AGT=문법 주어` 또는 `THM=문법 목적어`를 등식으로 강요하지 않는다.
- 역방향 적용 범위: SRL 술어가 문장 마지막 원문 어절에서 시작하고, 술어 이전에 유효 명시 `AGT`와 `THM` span이 각각 존재하는 위치를 gold-core 기회로 센다. 해당 위치에서 raw S/O 사건 자체의 포착률, 두 후보가 서로 다른 gold argument에 포함되는 비율, S→AGT/O→THM과 반대 조합을 나눠 센다. SRL에 표식이 없는 표현을 참 음성으로 취급하지 않는다.

## 사전 판별과 자원

FIT raw 사건 3,718개/524문서 재현과 유효 span 불일치 수·장르별 분모를 먼저 확인한다. raw 사건이 있는 문장 중 **SRL 항목이 하나라도 있는 층**에서 raw 술어 위치가 SRL predicate에 맞는 비율, 그 위치에서 S/O 각각·둘 다 서로 다른 argument에 맞는 비율, gold-core 위치 포착률을 보고한다. 정렬 raw 술어 ≥100곳/≥30문서가 아니면 `INCONCLUSIVE_ANNOTATION_COVERAGE`. 이 표본 관문을 넘고, 주 predicate 정렬≥60% 및 정렬된 술어에서 both_distinct≥40%, gold-core raw 두 논항 포착≥30%를 모두 만족하면 `SURFACE_EVENT_ALIGNMENT_HIGH`; 그 외는 `SURFACE_EVENT_ALIGNMENT_LIMITED`. 실패를 곧바로 원문 술어가 거짓이라고 확대하지 않고 주석 커버리지와 표면 추정기 범위를 분리한다. 문턱은 결과 전에 고정한다.

CPU 본실행≤60초/256MiB, 독립 감사≤60초/256MiB, 누적≤120초. 외부 watchdog 강제. ZIP·B-17a 원시 결과/코드·계약/코드 hash를 실행 전 고정한다. 별도 감사가 FIT 문서·raw 사건·SRL 유효성·offset·label 분포·판정을 재계산한다. 원문 문장·개인명·HOLDOUT annotation을 산출물에 넣지 않고 집계만 남긴다. 현재 ①100%, ②83%(5/6), ③~⑥0%·대기.
