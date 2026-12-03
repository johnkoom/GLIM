# B90 실행 전 계약

질문: canonical 과거 어절의 합법 필드 변환을 TRAIN 후속에서 발견하고 실제 관측 우도로 학습하면, 같은 강한 부모와 COPY 보정보다 새 입력의 비복사 어절 예측을 개선하는가?

LM 장점: 단어마다 별도 출력행 없이 여러 입력 단어에 같은 작은 변환 프로그램/계수를 공유해 비복사 출력 경쟁에 개입한다. 단계②의 자연 전이 검증이며 ③~⑥ 또는 canonical 고유 품질 성공을 선취하지 않는다.

## 고정 자료와 비용

- 기존 B77 TRAIN26/10382 어절, B71의 고정 13문서 부모 두 개와 COUNT_ROUTE 그대로. TRAIN 부모 OOF이나 프로그램 발견/계수는 TRAIN 전체이므로 완전 OOF 선택이 아니다.
- θ 및 프로그램·학습 캐시를 freeze한 뒤 이미 노출된 개발 EVAL25/9080 어절만 읽는다. 다른 corpus/보호자료/GPU/teacher/유료 자원/봉인 해제 없음.
- 한 묶음 WATCH child 누적 wall time 120초, 메모리 512MiB. main 최대90초, audit는 남은 시간 안 최대30초. 구현 오류는 원본·실패 비용을 보존하고 계약/자연 판정 기준을 바꾸지 않는 수리만 허용한다.
- 부모 파일과 과거 closure 불변. B89 PARENTS.pkl 원문 재현 부모를 해시 검증해 사용. CPU 단일 수치 라이브러리 thread.

## 발견과 실행

- 과거 strict-Han 최근8어절. 프로그램 source 길이 1~16, FIRST/LAST 한 glyph의 CHO/JUNG/JONG 완전 필드 하나만 바꾼다. 입력 from 값이 맞을 때만 실행. 양성 후보 발견에 TRAIN target 사용, 예측 활성에는 target 사용 금지.
- TRUE descriptor `(distance,position,field,from,to)`; TOKEN `(distance,position,fromGlyph,toGlyph)`는 똑같은 TRAIN 한필드 변화 사건에서 발견한다. 한글 한 glyph 변화와 field 공유를 구분하는 제한된 대조이다.
- 각 family 관측 >=2, 서로 다른 source 전체어절 >=2, 문서 >=2. count 내림차순/descriptor 사전순으로 최대24. TOKEN도 같은 필터/최대24. 실제 후보 수/문서/source/glyph 다양성을 공개. 후보0이면 빈 모델 그대로 채점하고 지원 부족 기록; 필터 변경 없음.
- COPY_TILT: 원래 source distance 1~8의 관측 출력 indicator 8개. TRUE/TOKEN은 동일 8개와 각 family 선택 프로그램 indicator. 같은 출력 중복은 distinct word 질량 1회/서로 다른 feature score 합. COPY는 긴 source도 원래 그대로이고 변환 프로그램만 길이16 제한.
- Jamo 완전 필드 참조로 TRUE 실행 출력을 독립 대조한다. 같은 feature 예측은 동일하므로 이를 독립 학습 대조/GLIM 품질 소유권 증명으로 쓰지 않는다. SHUFFLE 효과는 이번 미측정이며 품질 소유권 주장 없음.

## 부모/학습

- R=기존 B71 문자 확률의 단어 경로 + B77 COUNT_ROUTE의 literal COPY/30boundary. EVAL에서 부모 두 개를 매 글자 평균한 뒤 단어 확률 곱; 어절 확률을 평균하지 않는다.
- State/Read/LegalOutput은 B89. Write는 TRAIN 관측 후보 장부/gradient, Compose는 guarded canonical field patch, Credit는 아래 관측 word NLL. 의미 역할은 제공도 발견도 하지 않으며 FIRST/LAST 문법은 사전 제공이다.
- Q(w,d|h)=R(w,d|h) exp(sum active theta)/Z. boundary는 모두 포함. 미선택·비한글·empty·EOS는 R/Z. R 밖 질량은 NONE*(1-sum distinct P0 word mass)+outside COPY mass. 계산 상쇄를 피할 수 없는 base rest<=1e-12이면 수치 미인증 중단, 후보/target 사후 필터 없음.
- terminal 집계색인은 각 count 주소의 30boundary count 합과 같은 backoff를 사용한다. 부모별 합을 먼저 계산하고 문자 평균. B89 직접 30조회와 대조. 범용 compiler이며 비트 고유 연산 이득으로 세지 않는다.
- 세 arm λ=1, θ0 시작, 무제약 L-BFGS-B maxiter200/maxfun1000, ftol1e-14/gtol1e-6. centered objective sum logZ - theta*target + λ||theta||²/2. 인증 ||gradient||²/(2λ)<=0.01 nat; fixed R/features 목적에만 global gap bound. 체크포인트를 assertion 전 저장. 최적화 미인증이면 평가 중단.

## 사전 판정

- 모든 원문 기호 분모, fallback/empty/boundary/nonHan/EOS 포함. R 원문 joint logprob을 B77 archived COUNT_ROUTE와 <=1e-10 대조한다.
- TRUE가 REF/COPY_TILT/TOKEN보다 전체 손실 및 관측전 새-source 위치 전체 손실에서 모두 개선해야 한다. 새-source는 실제 TRAIN pure-Han 전체어절 집합 밖 source가 있는 위치이며 target로 정의하지 않는다.
- 25문서 paired bootstrap2000(seed9001), 각 재표집에서 최강 대조를 재선택한 TRUE 우위 95% CI 하한 >0. 새-source 층도 동일 조건.
- 프로그램이 실제 생성한 비복사 정답 중 해당 실행 source가 TRAIN 미관측인 hit 최소20 source 전체값/8문서, 그 hit의 COPY_TILT 대비 이득>0. negative theta에 의한 거짓 후보 억제 gain과 실제 생성 hit gain을 분리한다. target로 고른 hit층은 진단이며 전체 예측 지표 대체 금지.
- 모두 통과하면 LIMITED_NATURAL_PROGRAM_SIGNAL. 표본 미달은 INCONCLUSIVE_TRANSFER_SAMPLE, 표본 충분/추가우위 실패는 NO_GAIN_IN_DYNAMIC_WORD_PROGRAM_SCOPE. 프로그램0은 NO_SUPPORTED_PROGRAM_IN_SCOPE. 어떠한 경우도 노출개발자료만으로 단계② 완료/GLIM 고유 품질/총비용/Transformer 성공 판정하지 않는다.
- 비용: native 변환/프로그램 후보 장부·부모/terminal색인/동적 특징 캐시/계수/temporary/WATCH를 공개한다. 비용 대조 미측정이므로 총비용 우위 주장 없음.

현재 순차 ①100%, ②83%(5/6), ③~⑥0%·대기, 목표0%. 실험 횟수로 달성률 가산하지 않는다.
