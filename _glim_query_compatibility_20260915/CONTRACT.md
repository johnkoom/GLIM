# 현재 문맥과 공유 후보의 후속 적합성 — 2026-09-15 사전 계약

질문: donor끼리의 일치만으로 실패했던 공유 선택에 현재 문맥의 과거 후속 경험을 연결하면,
새 문서의 예측 개선이 생기는가? `glim-experiment`의 작은 CPU 부품 진단이다.
기본 목표 GLIM_DEFAULT_GOAL.md, 기존 확률/합법 출력 계약은
_glim_sharing_exception_20260913/CONTRACT.md와 run.py를 그대로 따른다.
7개 후보 확률은 이전 실험과 같고, 선택기에 들어가는 정보만 바꾼다.

## 입력과 격리

FIT: _glim_relation_replication_20260912/TRAIN.jsonl, 51문서 66,248자.
SHA256 76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5.
새 TEST: NIKL_NEWSPAPER_2025_v1.0.zip / NIRW2500000001.json.
기존 donor-agreement의 제외 목록에 그 실험 TEST도 추가한다. 기존 파일은 중복 제외용 읽기만 한다.
문서 내용 길이+UTF8 SHA256, seed query-compatibility-98101:, mod5=0, 원래 순서,
0<문서길이<=8192, 완전 문서로 최소16384/최대24576자. 원문/비한글/EOS 포함.
코드/계약/입력 hash 기록. 모델 선택 잠금 이후 TEST 파싱. 현재 TEST 정답/확률은 특징에 사용하지 않는다.

## 고정 부분

문서순서 seed donor-fit-98002|, OOF 문서2fold와 내부A/B 분할은 이전과 동일.
beta={4,16,64} 중 BASE OOF최소, global=7후보 OOF최소, exact=4사건/2문서/2bits절약.
SUPPORT 특징=(역할, 자기관측량 구간, donor관측량 구간), AGREEMENT는 donorA/B 겹침 구간 추가.
OOF cell score=절약bits/(사건수+64), 32사건/4문서/문서2/3양수/총양수일 때만 사용.
동률 낮은 역할순, 양수score 없으면 BASE. 사건 정답이 credit를 바꾸지만 해당 사건 특징은 학습자료만 사용.

## 변경: QUERY_MATCH와 WRONG_QUERY

문맥 h=(a,b). 질의 기준분포는 이전 완성글자 b 뒤의 출력분포에서 정확 h의 출력을 뺀 것.
donor 역시 6개 GLIM 역할 중 하나를 생략한 집단에서 h의 출력을 뺀 것.
QUERY_MATCH는 질의A 대 donorB, 질의B 대 donorA의 정규화 출력분포 겹침 중 최소값을 쓴다.
모든 비교분포에 최소4사건이 없으면 구간0, 있으면 <.25/ .25~<.5/ >=.5의 구간1/2/3.
특징=(역할, 자기관측량구간, donor관측량구간, 질의적합성구간). 384개 가능한cell로 AGREEMENT와 같다.

WRONG_QUERY는 학습집단 내 한글 b를 후속관측수 floor(log2 N_b) 구간별로 순환 치환한다.
순서 SHA256(wrong-query-98103|+십진Unicode), 다음글자로 바꾸고 단독구간은 그대로.
치환 b'의 후속분포를 쓰고 b'=b일 때만 h를 뺀다. 미등록 b는 빈 분포.
각 OOF/FIT 학습집단에서만 mapping 구성, 변경비율 보고. 이는 대략적인 빈도 대조이며 완벽한
표본수/정보량 대조 또는 TRUE/SHUFFLE/TOKEN 소유권 검증은 아니다.
현재 문맥의 긴 의미 전체를 표현하는 가설은 아니고 마지막 완성글자의 조건부 후속 경험만 검사한다.
특히 앞글자 역할을 생략한 donor는 동일 b를 공유하므로 query anchor에 포함될 수 있다.
독립 A/B 문서로 직접 동일 사건 비교는 피하지만 이 구조적 겹침 자체가 효과 원인일 가능성은 남긴다.

## 판단과 비용

주후보 채택 신호: QUERY_MATCH가 BASE보다 >=.01 BPC, AGREEMENT보다 >=.005,
WRONG_QUERY보다 >=.005 개선을 모두 충족. 나머지 비교와 seen/unseen, 문서별 효과도 보고.
하나라도 미달이면 NO_GAIN_IN_SCOPE. 양수 조각은 따로 보존하고 사후 문턱/seed/후보 튜닝 없음.
CPU 준비30초/512MiB, 학습90초/256MiB, 독립감사90초/256MiB, 오류포함 child누적240초.
watchdog 메모리/시간 초과 즉시 중단. GPU/외부 모델/네트워크 데이터 없음.
독립 원문Counter+Unicode주소+Fraction 겹침으로 9상태/OOFcredit/선택/확률 검산.
전달된 후보 확률 상태9개가 이전 실험과 byte 동일한지도 확인한다.
작동하면 부품 신호이며 일반 알고리즘 신규성/GLIM 고유 이점/전체LM 승리를 대신하지 않는다.
현재②83%(5/6), ③~⑥0% 대기. 채택 및 재현 기준 없이 진척률을 올리지 않는다.
