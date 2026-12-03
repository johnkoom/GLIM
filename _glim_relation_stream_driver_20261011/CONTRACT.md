# 원문 stream 연결 합성 진단

변경: 검증된 문서 제외 부모/125셀 관계 kernel/certified solver/FIXED 출력을 raw event driver로 연결한다. 학습은 각 문서를 제외한 R에서 전체 글자/경계/비한글/EOS 손실로 12관계 계수를 학습한다. FIT 뒤 전체 FIT 부모와 FIXED count 및 계수를 직렬화해 동결하고 별도 합성 문서를 채점한다. 관계 역할은 입력 prefix의 마지막 최대4개 글자 C/V/T 동일성이다. 역할 자체의 자동 발견을 주장하지 않는다.

LM 기대 이득: 다른 글자에서도 같은 부분 관계를 공유한다. 가까운 B114는 직전 종성에 고정된 count chain이고 B142는 학습 선택이 FIXED에 졌다. 이번 후보는 최대4위치의 부분 관계를 공동 정규화하고 전체 원문 Credit로 가중치를 학습한다. 성능 성공은 이 연결 검사로 선언하지 않는다.

FIT 합성 문자열 `가 나 가 나.`, `기 니 기 니니.`, `구 누 구 누니.`. CHECK 합성 문자열 `가 나 구 누니.`, `A\t가 😀.`. 기존 codec만 읽고 자연 parent/count/원문은 읽지 않는다. 학습 fit1회, ridge1/bound2, zero 시작, solver 원래 종료 gap1e-7/200갱신 유지. 결과와 iteration을 관문 전에 저장한다. TRUE/R/FIXED 세 출력의 전체 원문 score와 저장/재로딩 일치를 검사한다. 독립 Unicode C/V/T enum으로 FIT 모든 행의 정규화/손실을 비교한다. CHECK로 선택/튜닝하지 않는다.

CPU child1, 30초/256MiB, artifact8MiB/log2MiB. 1회 실행, 자동 재실행 없음. 실패는 입력/구현/수치/상한으로 구분하고 보존한다. PASS는 합성 연결 범위이며 자연 실행 계약 준비 완료가 아니다. 거리1/globalHAN/SHUFFLE/독립JAMO 학습 대조, 문서별 audit/효과 문턱/총비용 계측은 후속 준비에 필요하다. 단계100/83/0/0/0/0 유지.
