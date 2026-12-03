# B79: 부분 필드 프로그램과 source 결속의 공동 책임 학습

LM 장점: 새 word값을 다시 쓸 때 단어 이름별 관계표 대신 여러 단어에서 재사용하는 내부 필드 비교로 맞는 source를 고른다. 경로는 `완료 packed58 단어/원문 위치 → 과거 context-reader/field 비교 → source 결속 → 프로그램×거리 공동 posterior Credit → 전체어절+경계 손실`이다. B78 raw query/자기 anchor/거리만으로 같은 A/B 상대 odds를 주는 두 문맥을 추가 context와 source 내부 비교로 구별한다. B37/B38은 이미 내부 frame 구별을 했으므로 내부 bit 추가 자체를 새 발명이라 하지 않는다. B38/B47/B51~58의 문자 Fork/변환 보정 대신 여러 reader-program/source 결속을 전체어절 우도로 공동 경쟁시키는 연결을 시험한다. 범용 조건부 copy mixture이며 의미 query/연산자 자동 발명/역사 전체 신규성 인증 아님.

고정 TRAIN26/EVAL25·B77 부모/COUNT_ROUTE/8source/wholeword+whitespace+EOS 계약. 기존 노출 개발 평가, 독립최종검증 아님. 변경되지 않은 부모/encoder/우도/COUNT fit 감사는 hash 재사용. EVAL 의미 파싱은 TRAIN_FREEZE 후에만. GPU/새corpus/외부teacher/보호자료/봉인재실행 없음. CPU child총120초/512MiB/thread1: smoke10/main40/audit60/오류잔여10. 모든 시도 누적·보존, 결과 후 threshold/언어/πprior/iteration/seed 변경 없음.

## State / Read / Compose / Write / Credit / LegalOutput

State는 완료 raw whitespace chunk 순서와 최근8 완료 pure-Han source occurrence의 word/원문 chunk번호다. 문서 reset, empty/비한글 chunk 보존. pure-Han word를 원래 순서대로58bit frame을 이어 packed integer로 보존한다. 비한글 word는 frame없음. FIRST/LAST는 첫/끝 frame, INNER2는 길이>=3에서 끝에서두번째 frame; 짧으면NULL. Reader는 현재 target전 rawchunk lag1/2/3이다.

프로그램189개: lag3 × contextframe3 × sourceframe3 × CHO/JUNG/JONG nonempty7mask. 전체 필드는 길이header+payload를 함께 읽는 native mask다. Read는 두 frame이 있고 source chunk번호가 reader chunk번호보다 **엄격히 작으며**, 지정 완전 필드들이 같은 source를 결속한다. reader 자신/미래target은 결속되지 않는다. 단어 이름을 프로그램 주소에 넣지 않는다. 프로그램 언어는 사람이 정한 유한 후보군이며 프로그램 weights를 학습하는 것이다.

COUNT_ROUTE의 NONE+missing BASE mass b와 유효 COPY mass c를 모든 expert에서 고정한다. ROOT expert는COUNT 전체분포. expert(r,j)는 프로그램r가source거리j에결속하면 COPY질량c를해당wholeword에할당, 불결속이면COUNT로복귀한다. BASE질량b는항상동일하다. 중복word는확률합, 경계/EOS는동일기존COPY성분이며 전체합법분포다. πroot+π[r,j] simplex를 초기ROOT=.5/나머지.5균등에서 학습한다.

관측전체어절 likelihood의 프로그램×거리 jointposterior를 합해π를갱신한다. prior의사관측총1(ROOT.5/나머지.5균등),40회EM고정. 모든expert likelihood가같은비복사TRAIN행의log항은상수이므로빼고copy-positive 목적의EM을한다. full-rowEM40과같은경로나계수라고하지않으며full원문목적과상수차임을검산한다. 책임량에는BASE/COPY ambiguity도포함된다. frozenEVAL에서는Write/fit없음. 새로운비트변환출력/미관측word합성은없다.

## 대조 / 지표

COUNT_ROUTE 고정. TRUE189; TIME_ONLY189(시간/frame유효성만,필드비교없음); GLYPH189(7mask를모두완전glyph일치로반복해같은배열용량,함수가족은27); SINGLE_FIELD81(CHO/JUNG/JONG 각한필드); SHUFFLE189(seed7901 glyph→합법canonical codebook permutation); JAMO189(Unicode 자모3값별도구현·동일정보·별도fit). TRUE_SWAP은frozenTRUE의matchingflags를 **프로그램별시간/frame eligible source집합 안에서만**역순재결속해eligible와match수를보존한다.

JAMO는TRUE와정확동치여야한다. TRUE가JAMO보다좋아야한다는불가능한관문은두지않으며GLIM고유품질은주장하지않는다. TRUE 대SINGLE은언어용량/prior배분도달라두필드결합의유일필요성증명이아님. packed실행/총비용/전력/Transformer비교미측정.

사전LIMITED_JOINT_BINDING_GAIN: TRUE전체손실과관측전unseen-pool층손실이COUNT/TIME_ONLY/GLYPH/SINGLE_FIELD/SHUFFLE/TRUE_SWAP보다모두낮음; 문서bootstrap2000 seed7901에서TRUE−COUNT와TRUE−가장강한비TRUE대조95%하한모두>0; 후자는각재표집에서대조를다시선택하여min gain으로계산; 실제TRAIN밖copiedtarget>=20word종류/8문서. 미표본INCONCLUSIVE_SAMPLE, 그외실패NO_GAIN_IN_JOINT_BINDING_SCOPE. 음성EVAL차이는COUNT와정확0이어야하고조작된toy표현반례/일반확률질량/EM jointcounts/reducedobjective/eligible-swap/독립raw/read/fit/모든점수/CI검산이필수다. 반례는인공표현확인이지자연법칙증거가아님.

①100%,②83%(5/6)기존체크리스트현재,③~⑥0대기,목표0%·기존goal활성. 이번작업은입력검사만으로끝내지않고같은전체EVAL까지닫는다.
