# B77: 단어 이름을 지운 결속 패턴의 자연 복사 선택

LM 경로: 완료 어절의 canonical 동일성 → 순서를 가진 등식 partition → TRAIN의 전체 어절 우도로 source/NONE 선택 학습 → 미노출 단어값의 호출 → 원문/경계/거짓 호출을 포함한 손실 감소. 기존 passive register/teacher-input 감사는 실제 RGS next-word 우도 학습의 실패 결과가 아니었다. exact 문자열 suffix PPM/AREM의 재실행이 아니다. 단, 이것은 **RGS 조건부 pointer/copy mixture**이며 새 의미주소 발명·모양의 의미 생성·GLIM 고유 품질로 부르지 않는다. RGS가 같은 두 문맥에서 실제 단어 내용에 따라 답이 달라지는 관계는 표현하지 못한다.

## Scope, 고정 입력, 자원

기존 B71 노출 TRAIN26/EVAL25와 두13부모를 그대로 사용한다. TRAIN base는 opposite13 OOF, EVAL base는 같은 두13부모의 매 문자 혼합이다. 원본 TRAIN_CACHE p와 EVAL_PROBABILITIES parent, ROWS의 doc/y를 고정 부모 점확률로 재사용하고 raw 문서와 글자별 정합을 확인한다. EOS 포함 원문 전체다. 이미 노출된 개발 자료이며 독립 최종 시험이 아니다. EVAL 문서/확률은 router/model/TRAIN freeze 저장 뒤에만 읽는다. 보호 corpus/GPU/외부모델/새 corpus/봉인 코드의 학습 재실행은 없다.

누적 child120초/512MiB/thread1: smoke10초, main40초, audit60초, 오류 수정 잔여10초. 변경되지 않은 encoder/부모 감사는 해시로 재사용하며 새 경로를 검산한다. 실패도 예산에 합산하고 source/LOCK/산출물을 보존한다.

## State/Write/Compose/Read/Credit/LegalOutput

State는 문서별 최근8개의 완료 pure-Han whitespace chunk를 순서있는 canonical58 codeword tuple로 보존한다. 비한글·문장부호가 붙은 chunk는 source에 넣지 않지만 모든 출력 채점에 남긴다. document 시작마다 리셋한다. 현재 chunk의 정답을 보기 **전** history를 읽는다. 각 history에서 처음 등장한 word값에 0,1,...를 부여한 restricted-growth string(RGS)을 key로 삼는다. 전체 word내용을 key에 넣지 않는다. 원문 공백/EOS 경계를 보존한다.

Write는 실제 chunk와 종료 경계를 관측한 후 source/program 책임량을 적립하는 TRAIN 학습이다. Compose는 같은 RGS key의 관측/책임 통계 합산이며 단어값을 다른 문서로 결속시키지 않는다. Read는 key의9확률 θ: NONE1개, 최근거리1..8개의 literal COPY. source가 없으면 해당 action은 BASE로 복귀한다. 동일 출력의 action은 질량을 **합산**한다. 같은 어절 안에서 latent action은 유지한다. 글자별로 새 source를 고르는 모델이 아니다.

BASE는 기존 부모의 normalized scalar/EOS autoregressive likelihood P0(w,d|h)다. d는 Python whitespace scalar 또는 EOS(0x110000). COPY는 source의 전체 word를 그대로 생성한 후 TRAIN의 normalized boundary 분포 D(d)를 사용한다. 경계지원은 모든 Unicode whitespace scalar 및 EOS이며 TRAIN count+1 Dirichlet 평활이다. normalized mixture:
Q(w,d|h)=[θ0+sum_missing θj]P0(w,d|h)+D(d) sum_valid θj 1[w=source_j].
BASE는 모든 non-Han/empty/혼합 word와 종료를 처리한다. Q의 모든 action은 완전한 word+boundary 분포다. COPY가 다른 glyph를 바꾸거나 형태소를 발견한 것은 아니다. 한 어절을 읽으며 책임량을 Bayes 갱신하면 전체 우도와 동일한 조건부 출력이 된다. EOS는 document 종료이고 원문의 space/newline과 합치지 않는다.

Credit는 log Q의 latent posterior responsibility다. 정답에 맞는 source 하나를 hard label로 주지 않는다. 미등록 source action은 BASE와 동일한 likelihood. TRAIN 40회 EM 고정: GLOBAL은9가중치에 합1 균등 pseudo-count; FREQ는8거리 균등 COPY와 NONE의2가중치; COUNT_ROUTE/RGS는 key별 9가중치에64*GLOBAL pseudo-count. 이것은 scalar categorical 확률 표이며 vector embedding을 만들지 않는다. 반복수/prior/기준은 EVAL 후 바꾸지 않는다. RGS/TOKEN identity-only 조건을 별도 표현으로 재구성해 동일한 key 및 독립 fit 일치를 확인한다. 부품의 identity 동형을 소유권으로 주장하지 않는다.

## 고정 대조 및 판정

BASE, FREQ, GLOBAL(거리별 최근성 학습), COUNT_ROUTE(각 거리 source의 history 빈도 tuple 조건), RGS(등식 partition 조건)를 같은 word 후보/경계/base로 비교한다. COUNT_ROUTE와 RGS는 동일 prior/iteration이며 key 수·파라미터·보존 비용을 공개한다. 묶음의 정확한 손실은 전체 원문 글자+EOS와 word chunk 두 분모로 보고한다. 음성/혼합/empty/EOS 거짓호출, 문서별 이득, source없는 위치를 포함한다.

TRAIN 전체 pure-Han word 집합에 없는 source가 현재 prior pool에1개 이상인 위치를 unseen-pool 층으로 정의한다. 그 층은 정답과 무관하다. 별도로 실제 copied target이 TRAIN word 집합에 없던 종류/문서 수를 보고한다. 보존 prefix/형태소 어근으로 부르지 않는다.

사전 LIMITED_GAIN: RGS가 전체 EVAL과 unseen-pool 모두에서 BASE/FREQ/GLOBAL/COUNT_ROUTE보다 낮은 logloss, 실제 미노출 copied target≥20종류/8문서, RGS-GLOBAL 문서 bootstrap2000회 seed7701의95%구간 하한>0. 표본미달은INCONCLUSIVE_TRANSFER_SAMPLE, 충분하지만 승패미달은NO_GAIN_IN_RGS_COPY_SCOPE. 이는②완료나 독립 GLIM/Transformer 승리 판정이 아니다. 양성도 구조·전체 비용 및 독립 재현 관문을 별도로 남긴다. cutoff/depth/wordscope/threshold 사후 변경 없음.

①100%,②83%기존 체크리스트,③~⑥0%대기,goal활성·목표0% 유지.
