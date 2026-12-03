# B89 강한 부모의 가상 전체 어절 조회

## LM 이점과 실제 다음 연결

canonical 내부 필드 프로그램 → 과거 source에서 서로 다른 전체 어절 생성 → 가상 어절의 실제 강한 부모 확률·모든 종료 경계 질량 → 관측 wholeword Credit와 정확 tilt → 이후 자연 관계 학습/미노출 단어/문서 전이·통합·구조총비용·Transformer 비교.

B88 부품의 유한 부모를 실제 B71/B77 부모 API로 연결한다. 약한 unigram geometric NONE나 고정128literal로 부모를 대신하지 않는다. 부모를 강하게 바꿨다는 자연 이득 주장도 아니다. 동결 부모의 동일 확률을 복원하는 구현 진단이다. 프로그래밍/확률 조회 부품을 전체 목표의 대체 성공으로 삼지 않는다.

## 입력·부모 동결

기존 B71 TRAIN26의 TRAIN_ROWS.y/doc/EOS, TRAIN_CACHE.p, REGISTRY 13doc두fold, PARENTS.npz를 사용한다. B77 TRAIN_RECORDS/TRAIN_L/동결MODEL/BOUNDARY를 대조한다. 새 corpus·B25FIT106 전체 내용·EVAL/CAL/TEST/HOLDOUT 내용·GPU·외부pretrained/teacher·유료 자원 없음. B88 closure는 코드·계약/부품 증거 hash로 상속한다.

원래 전체FIT106에서 만든 word/prefix numeric ID 사전은 저장되지 않았다. raw TRAIN26 target stream에서 같은 어절 경계/trim 조건을 재구성하고 각13부모의 U/c1/c2/u/RECENT count를 string/tuple 주소로 복원한다. 동일 data·fixed count learner·alpha(1,16,16,32,32)이며 새 관측이나 hyperparameter/관계 θ 학습은 없다. 임의 단사 ID의 일대일 재주소는 동일 key equality·counts를 보존한다. U/c1/c2 archive counts는 직접 확인하고 u/RECENT는 row확률 전체재현과 주소별 output count profile로 확인한다. 입력 hash·기존 closure는 불변이다.

## State/Write/Compose/Read/Credit/LegalOutput

State: original previous2/previous scalar·currentword prefix·rawtrimmedHan history·strictwholeword COPY history, 2fixed 부모 count tables, B77COUNT_ROUTE weights. 원문 서열·source 전체 문자열을 보존하고 learned embedding이 없다. 이 상태 자체를 새 역할학습이라고 하지 않는다.

Write: parent count 복원 때만 기존 TRAIN 정답 stream을 같은 순서로 한 번 센다. doc context 초기화, 부모는 해당 fixed13doc에만 카운트를 가진다. virtualquery/tilt 때 부모와 history를 갱신하지 않는다. 종료 경계 앞에서 원래 prefix로 확률 계산 후 원문 history를 업데이트한다.

Compose: 같은 root h에서 공통 virtualprefix의 문자 상태와 누적 logprob만 trie로 공유한다. source/context가 다른 root는 합치지 않는다. 문자별 두부모 평균의 곱과 어절별 부모확률 평균은 일반적으로 다르며 CHAR_MIX mode는 전자를 유지한다. COPY는 B77 wholeword latent mixture로 합성한다.

Read: OOF(doc)에서는 반대13부모, CHAR_MIX에서는 각 가상 문자마다 두13부모의 scalar 평균. internal word scalar는 whitespace/EOS가 없어야 한다. virtual character마다 prev2/prev/prefix만 갱신하고 raw/COPYhistory는 word 종료 전까지 유지한다. rawhistory는 B26 trailing-nonHan-trim 후 pureHan, COPYhistory는 B77 entireword strictHan이므로 같은 것으로 덮지 않는다. rawactive=history>=2 and len(prefix)<=4 and strictHan(prefix), empty prefix는 조건허용. 미관측 prefix/source는 해당 exact layer의0count fallback이다.

Credit: B88의 fixed θ=[.2,-.1,.35,-.4,0]와 제공5program을 사용해 실제 부모 R(word=x) 위의 gradient/normalizer 연결만 검사한다. 새로운 θ optimizer·rule generation/choice/call learning은 이번에 없다. naturalquality 평가 없음.

LegalOutput: scalar universe는 non-surrogate Unicode+EOS, normalized uniform base를 동일 Dirichlet count cascade에 적용. 모든 출력층 counts의total일치와 지원합법성으로 scalar 정규화. 고정count의 최대total과 alpha에서 모든 h의 EOS확률 양의 하한을 구하므로 P0word가 finite종료하는 정규화 joint임을 증명한다. 모든 Python whitespace scalar 및 EOS를 terminal에 합하고 실제경계 D를 COPY에 사용한다. r0=θ_NONE+missingθ, R(w,d)=r0 P0(w,d)+D(d)Σvalid-hitθ; R(word=w)=r0 P0(word=w)+Σvalid-hitθ. X밖 rest는 copy외부질량과 P0밖질량을 분리 계산하며 이를 다 없어진 비용으로 세지 않는다.

## 실행·비교·판정

1. 모든 TRAIN scalar와 원래 CACHE, active/source cue, 모든 B77 word·경계·source pool·lp·literalCOPY hit/BASE likelihood를 재현한다. 누적lp 차1e−10, scalar절대차1e−12/상대차1e−12.
2. 각parent-fold의 시간순 첫16 eligible chunk start만 probe한다. 조건은 past-only: rawhistory>=2, COPYhistory>=2, 마지막COPYword 길이1..16. 현재/후속 정답 word 또는 gain을 선택에 사용하지 않는다. 제공5program identity중복/firstCHO5/lastJONG1/invalidpos99는 B88에서고정한다. 프로그램source는 가장최근COPYword다. 각probe에 emptyword/고정nonHan x🙂도 query한다. 새로운 후보/bit/seed/grid 없음.
3. bulktrie vs 독립 per-word query, 모든30개내외 terminal의 합/wordmarginal, 중복word 처리, θ0원래R, 원문과 다른 virtualword 부모조회, 잘못된점확률/어절별부모혼합 반례, encoder vsUnicode field변환을 검사한다. 같은 정보를 자모로 모사가능하므로 이 부품은 GLIM소유권 비교가 아니다.
4. audit는 별도 vectorized sorted numeric 주소표에서 다른 lookup 방식으로 scalar·boundary·prefix 실행을 대조하고 동결 archive replay도 검산한다. 문자열 주소 복원/virtualquery의 공통 계약이 있으므로 완전히 독립 rawcorpus 재학습이라고 하지 않는다.

판정 PASS_VIRTUAL_WORD_PARENT_INTERFACE: 모든재현/정규화·합법성/virtualmarginal/θ0/gradient 허용오차 통과. 오류면 IMPLEMENTATION_MISMATCH·부족한부모자료면 INCONCLUSIVE_PARENT_RECONSTRUCTION. 자연 관계/새단어 전이/총비용/Transformer 이득 판정과 분리한다. 구현/검산시 routine 오류는 동일계약/예산내 로그보존 후 수리, 부모나 허용오차를 평가결과에 맞추지 않는다.

CPU 누적120초, main<=50,audit<=60,512MiB,thread1. 입력Train26/모든originalrows·wordchunks 검산, virtual32probe/5program 고정, run1+audit1(오류시 남은예산수리). 원본B71/B77/B88 artifact변경없음. ①100%,②83%(5/6),③~⑥0대기, 목표0·원래goal활성.
