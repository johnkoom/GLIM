# 구조 공유와 문맥별 예외 학습: 개발 문서 진단

2026-09-13 사용자 ㄱㄱ: 비트 구조의 경험 공유와 예외 구분 가설의 작은 CPU 검사.
glim-experiment 적용. 기존후보32/AREM/HCTW/DCLV2/ELCC/RPNI/quotient/suffix 모델 재실행 없음.
기존 Masked Prefix Memory의 단어 prefix/type/LR 조합과 다르게 고정2문자 문맥의 실제
후속 공동카운트와 문맥별 공유 차단을 검사한다. 필드 제거 자체는 기존 아이디어이며 신규 발명 주장 없음.

질문: 문맥 간 부분구조 공유가 예측에 유용한가? 학습문서 교차검증에서 찾은 예외가
다른 문서에서도 공유의 손실을 줄이는가? 공유가 나쁜 모델을 기준선까지 되돌리는 것만으로 통과하지 않는다.

입력: _glim_relation_replication_20260912/TRAIN.jsonl, SHA256
76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5.
51문서66,248자를 이미 다른 개발 진단에 사용했다. 이번 결과는 처음 보는 독립 최종평가가 아니다.
원문 문단/HTML/구분자 그대로, 문단별 EOS, 연결/정규화 없음. 기존 CAL/TEST 미열람.
문서ID를 SHA256('sharing-exception-97901|'+ID)순으로 정렬, 앞38문서FIT/뒤13문서DEVTEST.
FIT 순서짝/홀2fold. 학습/검사 문서 교집합0, 정확 중복 문단 발견 시 입력부적합으로 중단.
prepare만 전체입력을 읽어분리. 주학습은 모델잠금 후 DEVTEST를 처음 파싱. seed 재탐색 없음.

확률과 상태:
- 원문 Unicode scalar+EOS(U=1,112,065), 시작기호-2,-1은 입력 전용.
- P0=(전역count+8/U)/(전체사건+8).
- P1=(직전문자count+16P0)/(직전문자사건+16).
- BASE=(두문자count+beta*P1)/(두문자사건+beta).
- 한글두문맥h의 canonical6필드 중 d하나를 제거한5필드 주소로 공동출력카운트를 합산.
  donor D는 해당 그룹 총카운트에서 h 자신의 카운트를 뺀 값. 경험 중복 합산을 피한다.
- G_d=(D_count+32P1)/(D_total+32).
- SHARE_d=(두문자count+beta*G_d)/(두문자사건+beta). 비HH는 BASE와동일.
- 전부 양수·합법 공동분포. 독립 출력비트곱/문자치환은 하지 않는다.

State/Write: 전역/직전/두문자/6종부분주소의 완성출력Counter 및 문맥별 공유차단 비트.
Compose: 고정주소/문단정의에서 카운트 합산가능; shard별로배운예외의합이전역최적이라는주장은없음.
Read: 기본 자기문맥카운트는 보존; 선택된 공유주소를 쓰거나 해당문맥에서 BASE로돌아감.
Credit: 다른 FIT문서 fold에서의 손실이 어떤공유필드와 어떤예외를쓸지바꿈.
LegalOutput: 같은완성문자분포의 Dirichlet 결합. 모든scalar/EOS 양수정규화.

선택 절차(전부 FIT OOF):
1. beta={4,16,64} BASE 전체사건loss 최소. 1e-9bit 동률은 작은beta.
2. 선택beta에서 SHARE_d6개 중 전체OOF loss 최소 d(동률 작은d). ALWAYS는 이 d를 적용.
3. 문맥h별 OOF 추가bits=ALWAYS loss-BASE loss. 추가bits>2인 문맥을 예외로 선택.
   최대1,024개, 추가bits내림차순/문맥코드순. 예외이면공유차단, 아니면ALWAYS.
4. MATCHED는 같은예외수를 FIT전체문맥빈도 floor(log2 N_h) 구간별로 유지하고,
   각구간 후보를 SHA256('97903|h')순으로 골라 차단. OOF에서관측된 HH문맥만후보.
   같은예외수/빈도구간 대조이며 실제빈도정확일치나 GLIM표현SHUFFLE은아님.
5. FIT전체로 카운트재학습 후 잠금. DEVTEST로 beta/d/예외/문턱 변경없음.

비교: BASE / ALWAYS / ADAPT(학습예외) / MATCHED(같은수대조).
사전문턱: ADAPT가 전체원문BPC에서 BASE와 ALWAYS 각각>=0.01 개선,
MATCHED보다>=0.005 개선하면 LIMITED_SIGNAL_COMPONENT, 그외 NO_GAIN_IN_SCOPE.
BPC는 원문 글자 loss/원문글자수, EOS는 별도 및 EOS포함전체손실도별도.
OOF자료나규모를추가탐색하지않는다. 이부품만으로②채택/③진입/GLIM고유우위판정하지않음.
추가진단: 차단된검사사건수/고유문맥/문서별손실과동작분해. 양성선별후반복실행없음.
현재예측기는 원문카운트와공유장부를모두유지하므로 압축/속도이득은검사하지않는다.

자원: prepare/run/audit 및오류수정 누적240초, 각256MiB. 기본30/90/90초+오류수정잔여30초.
watchdog 강제, CPU만. 시작시입력/encoder/goal/계약/코드hash 잠금, 완료시불변확인.
독립검산: raw Counter 재집계와 Unicode 역할주소의 독립확률식으로 OOF선택/예외/
모든DEVTEST확률/BPC/EOS를검증. 주실행의확률함수재사용없음.
①100%,②83%,③~⑥0%유지. 새자연최종평가와표현대조는후속통합검사의별도요건.
