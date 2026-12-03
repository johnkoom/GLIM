# 진행 상태에 따른 비트 분포 사용 — 새 문서 CPU 진단

2026-09-10. 직전 구체화한 진행 상태 선택 진단에 대한 사용자 ㄱㄱ 범위.
이전 오류 감사 TEST는 가설 생성에만 사용했다. 새 문서와 정확 비공백 문단을
기존 selector, soft-rules, natural-pair, residual-condition 자료와 겹치지 않게 뽑는다.
같은 뉴스 archive/member, 새 salt progress-gate-97401. 전체 문서 TRAIN>=65536,
CAL>=16384, TEST>=16384자; 문서당<=8192자. 정규화 없이 문단/EOS/비한글 포함.

공통 분포는 residual-condition base/learner의 계약을 유지한다. 보조 분포는
이전 발견된 canonical58 bit10(앞 글자)/bit15(직전 글자)의 네 갈래로 고정하고
새 TRAIN으로 완성 문자 카운트만 재학습한다. 이 비트의 새 탐색이나 구조 소유권 검증은 없다.
바꾸는 것은 보조 분포 사용량 eta의 과거 조건뿐이다. 마지막 두 글자가 모두
한글인 HH 위치만 적용한다. 전체 Unicode+EOS의 정상화된 공동 분포를 유지한다.

네 whole-document TRAIN prefix 8192/16384/32768/65536자 각각을 사용한다.
TRAIN 문서 appearance index 짝/홀로 2fold: 다른 fold에서 만든 빈도로 검증한다.
모든 OOF 손실은 EOS 포함. OOF STRONG 33설정을 먼저 고르고 해당 공통 설정에서
eta grid 0,1/16,1/8,1/4,1/2,1을 고른다. 동점 1e-9bits 이내는 작은 값 우선.

모델: STRONG; GLOBAL(eta 1개); RUN(연속 과거한글 2/3/4+에 eta 3개);
FREQ(그 fold TRAIN의 두 글자 문맥 관측 0/1~3/4+회에 eta 3개);
HASH(과거 원문에서 갱신하는 결정적 64bit hash의 세 구간에 eta 3개).
RUN을 '2 켜기/3 끄기'로 고정하지 않는다. 길이는 과거만으로 계산하고 문단마다0.
HASH는 직전까지 읽은 글자만 누적(FNV형: seed97402, xor(c+1),곱1099511628211,
mod2^64)하고, TRAIN 전체 HH의 RUN 세 범주 빈도 비율을 threshold로 쓴다.
이는 동일 3개 계수의 무의미 분할 대조로, RUN 빈도와 기대 비율만 맞춘다.
실제 빈도까지 같은 정확 shuffle 또는 독립 GLIM 구조 대조라고 부르지 않는다.

각 eta는 OOF 전체 문서의 해당 입력 범주 합계 오류로 선택한다. 전체 TRAIN에
기준선·보조 카운트를 refit하고, CAL에서 공통 STRONG33설정을 다시 선택한다.
각 모델에 같은 alpha grid 0,1/4,1/2,1을 CAL 선택해 eta에 곱한다.
OOF와 전체TRAIN의 분포 차이를 이 공통 축소로 보정한다. 미래 정답을 입력 상태에 쓰지 않는다.
모든 prefix의 모델/설정 잠금 후 TEST를 열어 5개 모델의 전체 원문 BPC와 EOS별도 비용을 계산한다.

주 판단: 최대 규모 RUN이 GLOBAL보다 >=0.01BPC 개선하고 95%문서 bootstrap 하한>0.
STRONG/FREQ/HASH와도 동일 효과 문턱을 따로 보고한다. 문서 bootstrap2000회 seed97403,
다중비교보정 없음. 네 규모는 같은 TEST를 쓰므로 독립 재현/스케일 법칙으로 주장하지 않는다.
중간 양성은 보존하되 최대 문턱을 대체하지 않는다. 테스트를 보고 seed/문턱/범주를 바꾸지 않는다.

State: 공통 완성문자 빈도장부+네 분기 빈도+eta와alpha; 문단내 마지막2글자,
포화길이와 hash 상태. Write: TRAIN 관측 카운트 누적. Compose: 같은 고정분기
카운트끼리 합산 가능하나 모델선택은 재계산 필요. Read: 현재 입력범주가 eta 선택.
Credit: 문서 OOF 손실과 CAL 손실이 각각 eta/alpha 선택. LegalOutput:
완성Unicode문자 분포의 양수 혼합, 금지 surrogate 제외, EOS 포함.

CPU 전체 child 누적360초. 준비512MiB/60초, 주실행192MiB/120초,
독립감사192MiB/180초. 코드 import/선택/refit/CAL/TEST 포함; 외부 watchdog 기록.
산출물32MiB 이하. GPU/외부모델/자동후속/봉인 재실행 없음. 기존 파일 보호 해시 확인.
독립 집계로 분기/상태/선택/확률/문서합/분할 중복과 정규화를 감사한다.
실패 시 원본 로그 보존하고 범위 안 구현 오류만 수정한다.
