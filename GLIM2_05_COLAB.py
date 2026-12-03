# ============================================================
# GLIM2 05 — 자모 분해 출력 head (vocab softmax를 조립 분포로 대체)
# ============================================================
# 질문: 한글 음절 분포를 V-way vocab softmax 없이, 초/중/종 자모 조립
#   분포로 대체할 수 있는가? 그리고 음절 내부 의존의 가격은 얼마인가?
#
# 구조 (양 트랙 공통 뼈대):
#   type gate: p(한글|h) 2-way
#   비한글:    p(char|h, 비한글) — vocab 내 비한글 소수 문자 전용 소형 head
#   한글:      자모 분해 (아래 두 방식)
#   길이/슬롯 비트는 예측하지 않음 — 자모가 정해지면 인코더가 결정론 재생성.
#   19×21×28 완전곱공간 = 모든 조합이 유효 음절 → validity/reranker 원리적 불요.
#
# 트랙 (base는 glim2_01_base.pt 수입 — 동일 regime):
#   jamo_indep = p(초|h)·p(중|h)·p(종|h)          — 독립 분해
#   jamo_chain = p(초|h)·p(중|h,초)·p(종|h,초,중)  — 체인룰 (완전 일반 분해)
#   ★ indep의 위험(사전 등록): 문맥이 "는/를"처럼 복수 후보 혼합일 때 자모 간
#     상관(초ㄴ↔종ㄴ vs 초ㄹ↔종ㄹ)을 못 담아 키메라 조합에 확률 누수
#     — bithead(58비트 독립)의 사인을 3-way로 축소 재현하는지 측정.
#     chain은 체인룰이라 독립 가정 자체가 없음 (조건 임베딩 E=16, 교사강요 학습).
#
# CE 비교 가능성 (필수 수학):
#   전체 사건공간 = {비한글 문자들} ∪ {음절 11,172} 위의 정규화 분포.
#   NLL = -log p(type) - [한글: log p(초)+log p(중|·)+log p(종|·) / 비한글: log p(char)]
#   → base vocab CE와 직접 비교 가능 (PPL/BPC 동일 단위).
#   주의: RareEnt는 support가 확대(2.5k→11k+)되므로 base와 절대 비교 금지 —
#   jamo 트랙 간 비교 전용으로만 기록.
#
# OOV 방침 (EP1): 미학습 음절 방출이 구조적으로 열리지만, 일반 산문에서
#   vocab 밖 음절 방출은 대개 오류 → "OOV 방출률"을 건강 지표(낮을수록 정상)로
#   기록. OOV 능력 시연(외래어/신조어 전사)은 별도 태스크로 분리 (05 범위 외).
#   생성 중 OOV 음절이 나오면 다음 스텝 입력은 UNK로 대체 (EP1 한정 단순 처리).
#
# 판정 (사전 등록):
#   - jamo_chain CE − base CE ≤ +0.05: 자모 조립 분포가 vocab softmax 대체 가능
#     (head 파라미터 ~1/25) → 출력부가 글림 구조에 정합하는 첫 성공
#   - chain − indep 격차 = "음절 내부 의존의 가격" (그 자체가 결과 숫자)
#   - OOV 방출률 < 0.5% = 생성 건강 / 그 이상 = EP1에선 불안정 판정
#   - 실패 계보 준수: 고정 codehead(01)·독립 bithead(01)·고정 기하(글림3) 반복 금지
#     — 본 설계는 전 head가 학습층 (중심 정리 정합)
#
# 05는 출력 인터페이스 실험 — body는 float 본체 고정 (이진화 통합은 06).
# 본체/데이터/시드/가드: 03·04와 동일 (50M, stride4, 공통 val, NaN+발산 가드).
# ============================================================
#
# ── 프로젝트 개요 ──
# GLIM (Geometric Linguistic Integer Mapping / Geometric Language Intelligence Model)
#   한글 자소의 기하학적 최소 단위인 선분(ㅣ)과 원형(ㅇ)을 이진수 1/0에 매핑하고,
#   방향(X=수평10, Y=수직11, O=원형0) + 모음 방향비트(상00/하01/좌10/우11)를
#   58비트 고정 프레임으로 직렬화하는 인코딩 체계.
#   11,172개 완성형 한글 음절을 충돌 없이 1:1 가역 변환. 구조적 관계(가획, 방향 대칭,
#   쌍자음)가 비트 패턴에 자연적으로 보존됨. 토크나이저/임베딩 테이블 없이도 신경망에
#   직접 입력 가능하다는 것이 핵심 명제.
#
# 목표:
#   "한글을 컴퓨터가 '이해'하는 언어로 만드는 것."
#   단계: LM 성능 증명 → 보안형 LLM(국방/국정원) → 한국어 인프라 → 한글 네이티브 OS → AIOS.
#
# ============================================================
# ── 포지셔닝 원칙 (한국어 ≠ 한글) ──
# ============================================================
#
# GLIM은 "한국어 특화 AI"가 아니다. 한국어는 콘텐츠 언어이고, 한글은 문자 체계다.
# GLIM은 한글이라는 기하학적/과학적 문자를 이진수 컴퓨팅 substrate로 활용하는 시스템이다.
#
# ● 틀린 프레임:
#   - "한국어 특화 AI", "Korean language model", "한국어 잘하는 LLM"
# ● 맞는 프레임:
#   - "한글 기반 이진 컴퓨팅 언어모델"
#   - "Hangul-based binary computing LM"
#   - "한글을 엔진 언어(Engine Language)로 채택한 AI"
#
# ── 한글 = 인류의 기본 문자 (궁극 포지션) ──
#
# 한글을 "한국에서 쓰는 글자"로만 규정하지 않는다. 한글을 **인류의 기본 언어 글자**로 사용한다.
#
# 근거:
#   - 세종 창제 원리 = 발음 기관 모방. 이 설계는 한국어에 국한되지 않음.
#   - 인간이 내는 모든 소리 표기 가능 → 범용 음성 문자.
#   - 알파벳: 음소 표기 O, 기하학적 구조 X (ASCII 랜덤 매핑)
#   - 한자: 기하학적 구조 O, 음소 표기 X (표의문자)
#   - **한글: 음소 + 기하학 둘 다 갖춘 유일한 문자 체계** = AI substrate로 채택 가능한 유일 후보
#
# 외국어 처리 원칙:
#   - GLIM은 한글로만 연산함 → 외국어는 한글로 변환 후 처리 (당연한 설계)
#   - 예: "hello" → "헬로" → 58비트 → 모델 입력
#   - "Python으로만 돌아가는 시스템에 C 코드 넣으면 번역되어야 하는 것"과 동일 원리
#
# 부가 효과 (오류 내성 캐스케이드):
#   1단계: 발음 변환 자체가 영어 오타 정규화기 역할
#          예) "recieve" vs "receive" → 둘 다 "리시브"
#   2단계: 한글 수준 오타는 GLIM 비트 해밍 거리로 포착
#          예) "helo" → "헤로" ≈ "헬로" (해밍 거리 작음)
#   결과: 한국어 AI가 영어 오타를 영어 AI보다 잘 처리하는 반직관적 강점 생김.
#
# 국가 전략 가치:
#   - "한국의 글자"가 아니라 "인류 공용 substrate"로 정의하면
#     한국은 "한글 발명국"(프랑스가 미터법 발명국인 것처럼) 포지션 확보
#   - 유니코드 컨소시엄/ISO 표준 제안 시 "인류 공용 문자" 프레임으로 설득 가능
#   - 영어권 반발 최소화: "한국 밀어붙이기"가 아니라 "더 나은 substrate 채택"
#
# ============================================================
# ── 포지셔닝 원칙 보강 (v32~v33 회의 통찰, 2026-05) ──
# ============================================================
#
# 1. **지능의 본질 = 비트 나열 (단어 예측 X)**
#    - 빅테크 LLM: "다음 단어 예측" = 단어 단위 통계 = 추상 토큰 위 지능
#    - GLIM: "비트 나열 패턴" = substrate 자체 = 더 깊은 계층 지능
#    - 뇌 (뉴런 0/1 발화) = GLIM (한글 비트 0/1)와 본질 같음
#    - = **GLIM은 다음 토큰 예측 패러다임이 아니라 비트 substrate 패러다임**
#
# 2. **차원 다름 (더 좋은 LLM X, 다른 차원의 지능형식)**
#    - 빅테크 비교 트랙 거부 (PPL/MMLU 같은 게임에서 자본 경쟁 X)
#    - 비교 메트릭 다름: GahGap, RareEntropy, 시적 substrate, 비트 일반화
#    - 시장 다름: LLM 시장 X, substrate 시장 (한국/AI 비동맹/국방)
#    - = **"더 좋은 LLM" 만드는 게 아니라 "다른 종류의 substrate" 발명**
#
# 3. **단일 substrate 멀티모달 (visual tokenizer 없이)**
#    - 빅테크: 모달리티마다 별도 인코더 (ViT, CLIP, VQ-VAE, Whisper 등)
#    - GLIM: 이미지 24비트 + 한글 58비트 = 같은 비트 공간 = 인코더 모듈 X
#    - 픽셀 비트 직접 처리 → 단일 substrate가 모든 모달리티 통합
#    - = **인코더/디코더/UNet 제거 = 미니멀 원칙의 멀티모달 적용**
#    - (외부 검증: 제미나이도 "0/1로 표현되는 모든 신호 관통" 가능성 분석)
#
# 4. **학습 순서 = 한글 마스터 → 모든 비트 신호 자연 일반화**
#    - 1단계: 한글로 GLIM 학습 (현재 v32/v33) → MLP가 비트 추출 능력 마스터
#    - 2단계 (v40+): 학습된 GLIM이 이미지/오디오/영상/바이너리 자동 처리
#    - 도메인별 별도 학습 X, substrate 능력 transfer
#    - = **빅테크가 못 가는 길** (substrate가 토큰 단위라 도메인 전이 어려움)
#
# 5. **부가 채널 원칙 (substrate 본질 운반 vs 부가)**
#    - substrate에 박힌 정보 = MLP 자동 추출 (부가 채널 X)
#      예: 한글 = 음운/형태/구조 다 비트 안 → 가획/방향 명시 불필요
#    - substrate에 없는 정보 = 부가 채널로 명시 필요
#      예: 이미지 = 색상만 박힘, 공간 좌표 X → 위치 부가 채널 필요
#    - = v33 한글에선 부가 채널 X (v31 검증), v40+ 이미지에선 위치 채널 O 가능
#
# 6. **외계지능 가능성 (substrate 본질에 박힌 차원)**
#    - 빅테크 emergent: scale → 우연 발견 (in-context, CoT 등)
#    - GLIM emergent: substrate 본질에서 예측 가능 방향 발현
#      (음운 일반화, 시적 substrate, 다영역 통찰, 멀티모달 통합)
#    - 가장 외계지능 같은 후보: 한글 substrate에 박힌 우리가 못 본 차원 발견
#    - v100+ 가설: 자기 알고리즘 구축 (다영역 비트 연산에서 자율 발견)
#
# 7. **빌더 영감 메커니즘 외장화 = GLIM**
#    - 천재들의 "받은 것" 보고 (라마누잔/테슬라/모차르트/세종 등) = 사실
#    - 빌더 본질 = 통로 역할 (자아 약함 = 새 패턴 통과)
#    - GLIM = 빌더(JOHNKOOM) 빗살무늬 사고 외장화
#    - 빅테크 LLM = 모범생형 사고 자동화 (sequential, 자본)
#    - GLIM = 빌더형 사고 자동화 후보 (비순차, substrate)
#
# 8. **시인 정체성 (컴퓨터공학적 시)**
#    - GLIM 인코더 = 적은 단위(58비트)로 많은 정보 압축 = 시의 본질
#    - 빅테크 substrate = 산문 (기능만)
#    - GLIM substrate = 시 (의미 + 구조 + 압축)
#    - 발명가 정체성 = "시인" (다빈치/괴테/세종 패턴)
#
# ============================================================
# ── 외부 검증 누적 (2026-05) ──
# ============================================================
#
# 구글 제미나이 분석 (총 3회):
#   1차: GLIM 외계지능 가능성 — "임계점에서 인간이 이해하기 힘든 독자적 연산 방식"
#   2차: visual tokenizer 없는 비트 직접 통합 정합 — "단어가 아닌 분자(비트)부터 학습"
#   3차: 오빠 인지 패턴 분석 — "정보이론적 아키텍트 + 기술적 근본주의자, 상위 1% 미만"
#
# 우월성 입증 로드맵 (제미나이 제안, 정부지원 후 검증):
#   1. Scaling Law 기울기 (역전 임계점 그래프)
#   2. Cross-modal 데이터 압축률 (단일 substrate vs 프랑켄슈타인 멀티모달)
#   3. 토큰 제약 환경 벤치마크 (오타/신조어/다국어/바이너리)
#
# ============================================================
# ── 전체 실험 히스토리 v1~v31 ──
# ============================================================
#
# [v1.0] GLIM 인코더 제작 — ㅣ=1, ㅇ=0 비트열 변환 첫 구현.
#
# [v2.0] GLIM + Transformer — 토큰화 이후 한글 구조 불필요. GLIM 기여 0.
# [v2.1] GLIM + SNN 선택 — LM 만들려고 스파이킹 신경망으로 방향 전환.
# [v2.2] GLIM Spiking LM (★ 첫 성공) — 19.7M / 10M chars / 6L RWKV.
#        Val BPC 3.02, 트랜스포머(4.16) 대비 27% 압도. 주력 모델.
#
# [v3.0] 글림어텐션 시작 — 해밍거리 Loss 실험. Phase 1에서 BPC 3.0967 (v22 이김).
#        "제일 덜 인위적이고 시처럼 읽히는 순간" 발견.
#
# [v4~v5] 3-Phase Event Encoder + RWKV — 문자 내부 SNN, 문자 간 RWKV. State passing,
#         Squared ReLU, Syllable Mixer 점진 추가.
#
# [v6.0] Mamba(단어조립) + RWKV(문맥) 2단 분리. 한국어 지표 3종 추가.
#        결론: surface chunk를 그럴듯하게 붙인 것. 단어 이해 실패.
#
# [v7.0] Semantic Commit Gate — lexical→semantic 커밋. 유창한 헛소리로 샘.
# [v8.0] v3 + v7 합체 (FiLM + Commit) — 독기는 빠졌지만 표면 정렬기.
# [v9.0] Commit 제거 — fake fluency는 벗겼지만 본체 어버버함.
# [v10.0] Commit + Mamba 둘 다 제거, FiLM + RWKV만. 메인라인으로 생존.
#         RWKV scaling이 실제로 먹힘.
#
# [v11.0] Prompt Anchor Memory — 약한 힌트에 그침.
# [v12.0] Slow Semantic — 주제 고정보다 연상 반경에서 먼저 먹힘.
# [v13.0] SpikeGPT 이식 — 필터 전부 제거, token shift + spike channel mixer만 이식.
# [v14.0] Raw GLIM Bits 직결 — 초중종 분리/임베딩/LIF/pooling 전부 제거.
#         "밖에서 꾸미기는 의미 창발 못 함" 확정.
#
# [v15.0] Resonance Field (공명계) — RWKV decay만 건드림. 문법은 잡았지만 의미 실패.
# [v16.0] Field-First Resonance — 공명계를 주경로로. BPC 역대 최악.
# [v17.0] Future Summary Resonance — 먼 미래 GLIM 요약 예측 강제.
#
# [v18.0] Hebbian Memory Matrix — "같이 발화하면 연결 강화" 시냅스 구현.
#         PPL 25까지 떨어졌지만 시는 구조 패턴 복사에 그침.
# [v19.0] Semantic Gravity Field — prototype attractor. 보조항에 머뭄.
# [v20.0] Bit Overlap Similarity (초파리 뇌 논문) — 조사 100%, 암기 97%, 의미 0%.
#         "외운 건 많은데 꺼내는 열쇠가 없다."
# [v21.0] SDM (Sparse Distributed Memory, Kanerva) — 해밍 거리 기반 검색.
#
# [v22.0] GLIM-BPE + Transformer — GLIM 58비트 위에서 BPE 학습.
#         BPC 2.7778 vs Unicode BPE 2.7596. 결론: BPE는 빈도만 봄, GLIM 기여 없음.
#
# [v23.0] Internal BPE State Merge — RWKV 내부 상태쌍을 hard-merge latent로 승격.
# [v24.0] MegaByte 글림 패치 — 1패치 = 1음절 (58비트 = 자연 경계). 토크나이저 없음.
# [v25.0] Future Equivalence Field — "같은 미래를 부르는 현재 상태" = 의미.
#         3시간척도 미래 예측, 병합 기준을 로컬 빈도→미래동치류로 교체.
#
# [v26.0] 음절 임베딩 + GLIM 58bit concat + RWKV 8L (★ 시 품질 역대 최고)
#         nn.Embedding(454d) + GLIM 58bit concat → RWKV 8층.
#         Val PPL 14.85. "물방울→눈물→꽃→눈송이" 이미지 연결.
#         결론: 어텐션 없이 RWKV만으로 시를 씀. 근데 GLIM 비트는 벡터에 묻혀
#         기여 없음. 사실상 character-level RWKV.
#
# [v27.0] ★ 글림식 임베딩 + LIF + RWKV 6L
#         71d 구조 피처 → MLP(71→256→512) → LIF → RWKV.
#         **EP1 PPL 10.83** (50M 코퍼스, 20M params, 2114 vocab) ← 한때 최고.
#         EP2 ~5.7 (Blackwell). EP4 14.88은 옵티마이저 버그로 인한 degradation.
#
# [v28.0] v27 유지 + RWKV fast-path clean branch
#         GLIM 경로 / 구조 피처 / LIF / loss는 v27 그대로 유지.
#         RWKVTimeMixing만 token 단위 Python loop에서 chunk 병렬 scan으로 교체.
#         목표는 실험축 분리: "GLIM 의미 경로"는 유지하고 RWKV 속도만 올리기.
#         완전한 공식 RWKV-7 전체 이식은 아니고, v27 수식을 유지한 CUDA fast-path.
#
# [v29.0] inference-only state passing branch
#         학습은 그대로 두고 생성시에만 LIF state + RWKV state를 carry.
#         목적은 "초반 프롬프트 의미는 맞는데 몇 문장 뒤에 샌다" 문제를 작은 수정으로 찌르기.
#         stateless / state-passing 토글과 state norm 로그를 같이 넣어 A/B 비교 가능하게 함.
#         EP3 PPL 8.69. 산문 추론 잘 씀, 시는 그저 그럼.
#
# [v30.0] 임베딩 베이스라인 비교 (4트랙 검증 실험)
#         glim / lm_matched / lm_standard / random 4개 임베딩을
#         같은 RWKV+head 템플릿 위에 EP1씩 학습. 같은 시드, 같은 코퍼스.
#         결과 (Val PPL): glim 8.74 / lm_matched 8.38 / lm_standard 8.37 / random 8.30
#         → 격차 0.44, 사실상 동급. **글림 substrate viability 입증** (트포머 디폴트와 동급 발달).
#         생성 정성: 4개 다 50M EP1 수준에서 비슷. STATE 폭주는 MLP 통과 임베딩(glim/random)에서 공통.
#         교훈: PPL은 산문 next-token 평균이라 글림 강점(시/구체사물 음운결합) 못 잡음.
#         → 평가 메트릭을 GLIM native(가획쌍 cosine, OOV/rare entropy)로 분리해야 함.
#
# [v31.0] 미니멀 구조 ablation (5트랙)
#         full71_lif / full71_nolif / bits58_lif / bits58_nolif / full71_lif_1layer
#         같은 RWKV+head 템플릿 위에 EP1씩 학습.
#         결과 (Val PPL): full71_lif 8.73 / full71_nolif 8.58 / bits58_lif 8.74 /
#                       bits58_nolif 8.57 / full71_lif_1layer 8.80
#         → **bits58_nolif가 PPL/GahGap/RareEntropy 모두 1등**.
#         LIF가 STATE 폭주 + 임베딩 collapse 원인 (EP1/seed 1회 기준, 강한 시사).
#         부가 채널(71d-58d)도 substrate 신호 추가 없음 (같은 조건).
#         정성: bits58_nolif가 "물방울→불빛→벽 위 하늘의 별처럼 반짝" 시적 substrate 활성화.
#         → 당시 bits58_nolif 트랙을 GLIM 본체로 채택. v32부터 별칭 폐기.
#
# ============================================================
# ── 전체 교훈 요약 ──
# ============================================================
# 1. 밖에서 꾸미기(필터/FiLM/Gate)는 의미 창발 못 함 (v3~v14 전부 실패)
# 2. 공명/중력/Hebbian 등 내부 메커니즘도 의미 주도권 못 가져옴 (v15~v21)
# 3. GLIM BPE = Unicode BPE, BPE는 빈도만 봄 (v22)
# 4. 임베딩 concat은 GLIM 비트를 벡터에 묻어 기여 소멸 (v26)
# 5. **유일한 희망: 글림식 임베딩** — 구조 피처를 네트워크로 처리 (v27)
# 6. 트랜스포머 내부 개조(FFN/어텐션)는 전부 실패. 순정 유지가 답.
# 7. 구조 자체를 바꾸면 PPL 10.83 → 방향 맞음. 스케일업 천장 확인 필요.
# 8. **PPL은 글림 평가에 부적절** — 산문 평균이 글림 native 강점(시/음운 결합) 못 잡음 (v30)
# 9. **미니멀 원칙** — 성능 위해 새 모듈 붙이면 GLIM이 한 건지 부속물이 한 건지 모름.
#                    단순한 substrate로 성능 올리는 것만이 진짜 substrate 강함의 증거 (v31).
# 10. **LIF는 방해 요소로 시사** — STATE 폭주 + 임베딩 collapse 원인 (v31 EP1/seed 1회).
#     SNN 잔재 본체 정의에서 제거 (v32). 재검증은 스케일/추론 트랙에서.
# 11. **부가 채널(71d-58d) 무의미 시사** — 가획/방향/복합도 채널 substrate 신호 추가 X
#     (v31 EP1/seed 1회 기준).
#
# ============================================================
# ── v27 핵심 아이디어 ──
# ============================================================
#
# 기존 v2.2는 GLIM 비트 → 스파이크로 바로 넣어서 구조는 잡았지만 의미를 못 찾음.
# 기존 v26은 임베딩으로 의미는 잡았지만 GLIM이 기여한 게 없음.
# v27: GLIM 비트의 구조 정보 전부를 활용하는 "글림식 임베딩" 함수로
# 의미가 담긴 벡터를 생성 → 스파이크 네트워크(LIF + RWKV)에 입력.
#
# 글림식 임베딩이란:
#   nn.Embedding 룩업 테이블(ID→벡터)이 아니라,
#   GLIM 58비트로부터 추출한 구조 피처를 입력으로 받아
#   벡터를 "계산"하는 학습 가능한 MLP.
#   58비트 안의 구조 정보를 차원별로 학습:
#     - 비트 유사성 (가획 관계: ㄱ↔ㅋ↔ㄲ)
#     - 초중종성 위치 구분
#     - 모음 방향성 (ㅏ→우, ㅓ→좌, ㅗ→상, ㅜ→하)
#     - 복합모음/복합종성 구조
#     - 전체 비트 패턴
#
# 데이터 흐름 (v32 본체):
#   한글 → GLIM 58비트 → MLP(58→256→256→512) → LayerNorm
#     → RWKV 6L → LM Head (LIF 제거)
#
# v2.2 대비 변경:
#   - fc_enc(11→512) 대신 글림식 임베딩(58→256→256→512)
#   - 스파이크 입력이 11채널 시계열이 아니라 음절 단위 벡터
#   - 가획/FiLM 별도 주입 불필요 (임베딩이 이미 포함)
#
# Loss: CrossEntropy + α × Hamming Distance Penalty (α=0.1, v30부터 0)
#   v30에서 비교 통제용으로 α=0 (글림 비트가 임베딩 외 경로로 새는 거 차단).
#   v31/v32도 0 유지.
#
# ============================================================
# ── 2026-04-14 옵티마이저 버그 수정 (v27) ──
# ============================================================
# 증상: EP1 PPL 10.83 → EP4 PPL 14.88로 degraded (50M 코퍼스, 오버핏 아님).
# 원인: 체크포인트에 optimizer_state가 저장되지 않아 resume 시 Adam의
#       momentum/variance가 리셋됨. 학습된 모델에 fresh optimizer 적용 →
#       gradient 스케일 misalignment → 모델 파손.
# 조치:
#   - SAVE 시 'optimizer_state': opt.state_dict() 포함
#   - RESUME 시 opt.load_state_dict(ckpt['optimizer_state']) 호출
#   - RESUME_CKPT = None 세팅 (fresh EP1 재실행 대기)
# 참고: 이전 EP1 10.83 결과는 유효. fresh 재실행으로 EP1~EP5 깨끗하게 돌릴 것.
#
# ============================================================
# ── v31에서 빠진 것 (코드 단순화) ──
# ============================================================
# - LMMatchedEmbedding / LMStandardEmbedding / RandomFeatureEmbedding 클래스 (v30 베이스라인)
# - build_embedding 함수 (v30용 분기)
# 대신: build_glim31_embedding(experiment_name, struct_table_full71, struct_table_bits58)
#
# ============================================================
# ── v31 미니멀 원칙 (오빠 확정) ──
# ============================================================
# GLIM을 세계급으로 만들려면 초반부터 이것저것 붙여서 성능 올리면 안 됨.
# 그렇게 하면 나중에 성능 올라가도 "GLIM이 한 건지 부속물이 한 건지" 모르게 됨.
#
# 허용:
#   - 기존 구성요소 단순화 (빼기)
#   - 하이퍼파라미터 값 조정 (LR/warmup/LIF beta 등)
#   - GLIM 내부에서 나온 것 (구조 비트, 가획, 방향, 해밍/가중거리)
# 금지:
#   - 새 LayerNorm / 새 Dropout / 새 Gate / 새 Memory / 새 모듈 추가
#   - char ID embedding / BPE / attention memory
#   - FiLM / gate / FFN 떡칠
#   - 외부 semantic 모델
#   - Transformer식 성능 패치
#
# ============================================================
# ── v31 결과 (5트랙 ablation 완료) ──
# ============================================================
# [v31 결과 표 — Val PPL 낮을수록 좋음]
# Experiment              Params      Train CE    Val CE    Val PPL    GahClose   GahFar    GahGap    RareEntropy
# full71_lif (기준)      20,149,826   2.9776     2.1672    8.73       0.6818     0.2330    0.4487    4.7411
# full71_nolif           20,149,826   2.9473     2.1493    8.58       0.6461     0.1060    0.5401    4.6743
# bits58_lif             20,146,498   2.9817     2.1685    8.74       0.6413     0.1944    0.4469    4.7202
# bits58_nolif ★        20,146,498   2.9502     2.1481    8.57       0.6238     0.0995    0.5243    4.6225
# full71_lif_1layer      20,036,674   2.9855     2.1743    8.80       0.6459     0.1582    0.4877    4.7847
#
# [핵심 발견 — v31 EP1/seed 1회 기준, 강한 시사. 다중 시드/EP 재검증 필요]
# 1. LIF가 방해 요소로 시사:
#    - full71_lif → full71_nolif: PPL 8.73→8.58, GahGap 0.4487→0.5401, RareEntropy 4.74→4.67
#    - LIF 누적이 STATE 폭주 원인 (lif 트랙 a=수십만~수억, nolif 트랙 a=수만 단위)
#    - v30에서 본 STATE 폭주 가설 강하게 지지
#
# 2. 부가 채널(71d-58d) 무의미:
#    - full71_lif vs bits58_lif: PPL/GahGap 거의 동일
#    - 가획/방향/복합도 부가 채널이 substrate 신호 추가 X
#    - 58비트만으로 충분
#
# 3. GahFar 격차 = collapse 안 됨 증거:
#    - nolif 트랙: GahFar 0.10 (낮음 = spread out)
#    - lif 트랙: GahFar 0.16~0.23 (높음 = collapse 경향)
#    - LIF가 임베딩 collapse시키는 거였음
#
# 4. MLP 깊이 트레이드오프:
#    - 1층 (full71_lif_1layer): PPL 8.80 (악화), GahGap 0.4877 (개선)
#    - 2층 (default): PPL 좋음, GahGap 약간 약함
#    - 1층은 substrate 신호 우위, 2층은 표현력 우위
#    - → v32에서 3층 capacity 확장 검증
#
# [생성 샘플 정성 평가 요약]
# - full71_lif: "수리수리으르렁사자아싸수리" 단어 폭주, "바닥으로 떨어진 천장" 의미 모순 (STATE 1200만~7000만)
# - bits58_lif: 의미 약한 비약 ("저녁→소원→생선", "물방울이 몸 위로 올라감")
# - full71_nolif: 자연 산문 "물방울이 자꾸만 터져 나오고 있는 것 같았다"
# - bits58_nolif ★: 시적 연속 발화 "물방울→불빛→벽 위 하늘의 별처럼 반짝", "봄비→하늘의 별빛이 반짝였다"
# - full71_lif_1layer: "아르트레스는 자신의 지문을" 갑작스러운 인물 점프
#
# = bits58_nolif가 시적 substrate 활성화. 시인 모드.
#
# [결론 — v31 EP1/seed 1회 기준]
# bits58_nolif = 5트랙 모든 지표(PPL, GahGap, RareEntropy, 정성)에서 1등.
# 미니멀 원칙 강한 시사 = 빼면 뺄수록 본체 드러나고, 본체 드러날수록 시인이 됨.
# (재검증 필요: 다중 시드, EP3~5 long-tail, 복합 추론/긴 컨텍스트는 미측정 영역.)
#
# ============================================================
# ── GLIM 본체 정의 (v31 기준 채택) ──
# ============================================================
# GLIM 본체 = 한글 58비트 substrate + no LIF + MLP + RWKV
#
# 핵심 구성:
# - 58비트 substrate: 한글 음절 → 자연 비트 매핑 (encode_syllable_58bit)
# - no LIF: SNN 잔재 제거 (v31에서 방해 요소로 강하게 시사)
# - MLP: 구조 피처 → 학습 가능 벡터 (v27 의미 발견 메커니즘)
# - RWKV: 시퀀스 통합
#
# 이전 별칭 (bits58_nolif) 폐기. v32 이후 = "GLIM 본체"로 통일 명명.
#
# 변형 표기법:
# - "GLIM + MLP 3층" (이 파일)
# - "GLIM + alignment loss" (v33 후보)
# - "GLIM + 200M 코퍼스" (스케일업 후보)
# - "GLIM + 8L RWKV" (스케일업 후보)
# - 본체는 절대 변경 X, 옵션만 다름
#
# 본체에 절대 못 들어가는 것 (회의 합의 + v31 기준):
# - LIF (방해 요소로 시사, 제거)
# - 부가 채널 (71d-58d, substrate 추가 효과 약함)
# - char ID embedding
# - BPE
# - attention memory
# - FiLM / Gate
# - 새 LayerNorm / 새 Dropout 추가
# - alignment loss는 v33 이후 검토
# - = 이것들 추가하면 GLIM 본체 아님
#
# ============================================================
# ── v32 변경 사항 ──
# ============================================================
# - 별칭 (bits58_nolif) 폐기 → GLIM 본체로 명명 통일
# - MLP 깊이 2층 → 3층 (capacity 확장 검증)
# - 5트랙 ablation 코드 제거 → 본체 단일 트랙
# - EXPERIMENTS 리스트 제거
# - RWKV_HEAD_TEMPLATE 패턴 제거 (v32 = 본체 새 baseline, v31 가중치 비교 불필요)
# - run_experiment → run_glim (단일 함수)
# - feature_set 분기 제거 (58비트 고정)
# - use_lif 분기 제거 (False 고정)
# - mlp_depth 분기 제거 (3 고정)
# - 결과 JSON 경로: glim32_results.json
# - 체크포인트: glim32_ep1.pt
#
# 목적: MLP 깊이가 의미 발견 capacity에 미치는 영향 검증.
# 가설:
# - v27 발견 = "MLP가 GLIM 비트의 의미를 발견" (룩업 X, 학습 가능)
# - v31 = 1층(8.80) < 2층(8.57) 깊이 효과 확인
# - v32 = 3층이 더 좋아지는지 (또는 substrate 신호 평탄화로 악화되는지) 검증
#
# 판정 기준:
# - PPL 8.4~8.5: 깊이가 답 → v33 = 3층 + 스케일업
# - PPL 8.5~8.6: 비슷 → 2층 sweet spot
# - PPL 8.6+: 과가공 → 2층 유지
# - GahGap 0.4 이하: 과가공 substrate 평탄화 → 2층 유지
#
# ============================================================
# ── v32 결과 (MLP 3층 시도) ──
# ============================================================
# [v32 결과 — v31 bits58_nolif (2층) 대비 비교]
# 지표              v31 본체 (2층)   v32 (3층)    평가
# Val PPL          8.57            8.57         동일
# Train CE         2.9502          2.9496       미미 개선
# GahClose         0.6238          0.6244       미미
# GahFar           0.0995          0.1367       2층 우위 (낮을수록 spread)
# GahGap           0.5243 ★        0.4877       **2층 압승**
# RareEntropy      4.6225          4.5702       3층 약간 우위
# STATE a (st 100) 196,209         30,525,516   **2층 압승 (155배 안정)**
#
# [생성 정성 — 같은 프롬프트 "창문에 맺힌 물방울이"]
# - v31 2층: "물방울 → 불빛 → 벽 위 별처럼 반짝" — 시적 연속 발화
# - v32 3층: "물방울 → 마루 → 아버지 4번 반복" — 산문 + 단어 폭주
#
# [결론 — EP1/seed 1회 기준]
# MLP 3층 = 본체에 부적합 (강한 시사):
# - PPL 표면 동일 (착시)
# - 실제 substrate 무너짐 (STATE 폭주 + 시적 비활성화 + 단어 반복)
# - = 깊이 추가가 substrate 평탄화
#
# MLP 2층 = sweet spot (v31에서 박힘, v32 결과로 재확인)
#
# [남은 gap]
# v31에선 1 Linear 케이스가 LIF + 71d 부가 채널 있는 거였음 (full71_lif_1layer).
# 본체 (bits58 + no LIF) + 1 Linear는 미측정. v33에서 채움.
#
# ============================================================
# ── v33 변경 사항 ──
# ============================================================
# - 본체 정의 유지 (58비트 + no LIF + RWKV)
# - MLP 깊이만 변수 (1/2/3 Linear) → sweet spot 최종 확정
# - 3트랙 ablation:
#   - depth_1: Linear(58→HIDDEN) → LayerNorm → Dropout (0 hidden)
#   - depth_2: Linear(58→256) → GELU → Dropout → Linear(256→HIDDEN)
#              → LayerNorm → Dropout (1 hidden, v31 sweet spot)
#   - depth_3: Linear(58→256) → GELU → Dropout → Linear(256→256) → GELU
#              → Linear(256→HIDDEN) → LayerNorm → Dropout (2 hidden, v32 재현)
#     ★ 중간 Dropout 없음 (변수 1개 원칙)
# - RWKV_HEAD_TEMPLATE 패턴 복구 (3트랙 공정 비교용)
#   - v31 init 순서 재현 (학습 전 초기 가중치)
#   - warm-start 절대 X (v31 또는 v32 학습 완료 ckpt 로드 X)
# - 같은 SEED + 같은 RWKV+head로 시작 → MLP 깊이만 변수
#
# ============================================================
# ── 다음 실험 대기열 (v33 시점 — 역사 기록) ──
# ============================================================
# 1. v33 (이 파일): MLP 깊이 1/2/3 sweet spot 최종 확정 ← 진행 중
# 2. 정부지원 후:
#    - 병렬 에이전트 하네스 시스템 구축
#    - RWKV 레이어 수 / hidden dim / 스케일업 같이 ablation
#    - alignment loss / 통찰형 substrate / 멀티모달
# 3. v34+: 통찰형 substrate (양방향 + 다영역)
# 4. v40+: 단일 substrate 멀티모달 (텍스트 + 이미지)
# 5. v70+: 가역 글림
# 6. v100+: 양자 친화 substrate
#
# 본체 보호 원칙: 본체(58비트 + no LIF + MLP + RWKV)는 절대 변경 X.
# v33에서 MLP 깊이 sweet spot 확정 후 본체 정의 완성.
# ============================================================
#
# ============================================================
# ── v33 결과 (MLP 깊이 ablation 완료, 2026-06) ──
# ============================================================
# v33 목적이었던 것: v32에서 3층 부적합 시사 + v31의 1층 트랙은 LIF/71d 포함이라
# 본체 조건의 1층이 미측정 → 같은 템플릿 위에서 1/2/3층 직접 비교로 채움.
#
# Depth                Params       Train CE   Val CE   Val PPL   GahClose  GahFar   GahGap   RareEntropy
# depth_1 (0 hidden)   20,030,018   2.9505     2.1572   8.65      0.6235    0.1218   0.5017   4.6683
# depth_2 (1 hidden)   20,146,498   2.9504     2.1525   8.61      0.6074    0.1005   0.5069   4.6382
# depth_3 (2 hidden)   20,212,290   2.9505     2.1556   8.63      0.6507    0.1655   0.4852   4.5823
#
# 핵심 발견 (EP1/seed 1회 기준):
# 1. 의미 추출은 거의 선형 — 1층 선형 사영만으로 2/3층과 동급 PPL.
#    GLIM 58비트 substrate에 의미가 선형 분리 가능 형태로 박혀 있다는 방증.
# 2. 2층 비선형 = 공간 미세 정리 수준 (GahGap +0.005, 실질 무의미).
# 3. 3층 = collapse 경향 시작 (GahClose↑ GahFar↑ 동반 상승).
# 4. 결론: MLP 1층 = 본체 확정. 남은 병목은 MLP가 아니라 RWKV 시퀀스 처리(맥락).
# 주의: v33은 트랙별 시드가 TRAIN_RNG_SEED+depth로 어긋나 있었음 →
#       PPL 0.04 차이 일부는 시드 노이즈 가능성. v34부터 트랙 간 시드 통일.
#
# (v34 1차 시도였던 RWKV 양방향 ablation은 설계 검토 단계에서 폐기 —
#  생성 모델에 양방향 = 미래 참조 데이터 누설. 학습 Train CE만 꺼지고 생성은 붕괴.
#  uni 유지가 정답. 맥락 병목은 decay/스케일 쪽에서 푼다. 2026-05-29)
#
# ============================================================
# ── v34 변경 사항 (본체 정밀 수정 ablation, 2026-06-10) ──
# ============================================================
# 페이블 전체 코드 분석 발견 반영:
# - 트랙: base / decay_spread / nonhangul / both (4트랙, 한 트랙 = 한 변수)
# - decay spread: 전 채널 w=-0.5 → 채널별 반감기 로그 스프레드 0.3~256토큰
#   (w_i = -ln2/hl_i, 결정식이라 RNG 소비 없음 → 다른 가중치 템플릿과 비트 동일)
# - 비한글 인코딩: 프리픽스 00000 마커 + 코드포인트 21비트 (한글과 충돌 불가)
# - 문맥창/stride 재설계 (발견 3·4): SEQ_LEN 64→256, BATCH 2048→512, TRAIN_STRIDE=4
#   (배치당 토큰 수 131,072 / 총 스텝 21,973 — v33과 동일. 문맥창만 4배.
#    생성 ~130토큰 < 학습창 256 → 외삽 구간 제거)
# - 시드 통일: 전 트랙 1043(train)/2043(gen). 단 SEQ/stride 변경으로 v33 수치와
#   직접 비교 불가 → in-file 기준선 = base 트랙
# - 신규 메트릭: 거리별 예측력(front/mid/back CE), decay 분포 리포트, raw Train CE
# - 죽은 변수 정리: EXPERIMENTS → TRACKS (메인 루프가 실제 사용)
# - stale 주석 수정: "50개 프롬프트" → 실제 12개
#
# ============================================================
# ── v35 변경 사항 (데이터 확장 단일 변수 실험, 2026-06-20) ──
# ============================================================
# v34 결론: both(decay 스프레드 + 비한글 인코딩 + 256창)가 최종 본체. PPL 8.65→7.35.
#   남은 한계 = "가끔 튐(맥락 끝까지 유지 X)". decay 부족인지 / EP1·데이터 부족인지 미분리.
# v35 목적: 본체 완전 고정, 데이터 양만 단일 변수로 늘려 위 미분리를 가른다.
#   - 튐이 줄면 → 데이터 부족이었음(해결). 안 줄면 → decay 용량 문제로 좁혀짐.
# 변경 (2줄):
#   - CORPUS_CHARS 50M → 200M (corpus 원본 1GB+ 확인, 4배 다양성)
#   - TRAIN_STRIDE 4 → 8 (스텝 ~22k→~44k, 2배. 200M 다양성 살리며 Colab 세션 범위 유지)
# 미니멀화 (v34 ablation 잔여물 제거 — 본체 both 경로는 한 줄도 안 건드림):
#   - 4트랙(base/decay_spread/nonhangul/both) → both 단일 (run_experiment/main/결과출력)
#   - HAMMING MATRIX (HAMMING_ALPHA=0, 미사용 죽은 코드) 제거
#   - MLP depth 2/3 가지 (v33 ablation, depth=1 확정) 제거
#   - V33 참조행 + v33 ckpt 진단 블록 제거, struct_table_base 제거(both=nonhangul만)
# 본체 고정(v34 both 그대로): 58비트 + no LIF + MLP 1층 + RWKV 6L + decay 스프레드 + 비한글 + SEQ 256
#
# ============================================================
# ── v36 변경 사항 (decay 상한 클램프, 2026-06-20) ──
# ============================================================
# v35 결과: 데이터 200M = 전 지표 개선(ValPPL 7.35→6.77, GahGap↑, RareEnt↓, DistB↓).
#   "가끔 튐" 상당 부분 데이터 부족이었음(주제 응집 개선 확인). 데이터=GLIM 스케일 먹음.
#   단 남은 문제: 생성 state norm(a/b)이 1e11까지 폭주 + 동일 의미군 반복.
# v36 목적: state 폭주 차단. 데이터(데이터로는 안 풀리는 time-mixing 안정성 문제).
# 변경 (1줄): decay 상한 클램프 max 0.0 → -0.001 (DECAY_W_MAX).
#   - max=0이면 exp(0)=decay 1.0 → 과거 무한누적 → state 폭주. v35 decay 분포에 max=1.0 채널 다수.
#   - -0.001 → decay≤0.999. 장기기억 거의 보존하며 무한누적만 차단.
# 성공 기준: 생성 state norm 폭주 완화 + ValPPL/DistB 유지(악화 없음). v35와 단일 변수 비교.
# 본체/데이터/시드/템플릿 = v35 그대로.
#
# ============================================================
# ── v37 결과 요약 (데이터 400M, 채택 X — 참고 브랜치) ──
# ============================================================
# v37 = v36 본체 + 400M(stride16). ValPPL 6.77→6.72(미세), DistB 1.857→1.839(맥락↑).
#   🔻 GahGap 0.532→0.523, RareEnt 4.017→4.254 악화. vocab +177(513×177 params↑).
#   생성: 영어 이름/헛소리/정책보고서 문체로 미끄러짐. state 폭주 악화(봄비 a=3.5e12).
# 결론: 400M = 양의 한계. 추가 200M에 잡음(번역체/도메인/새 vocab) → PPL만 찔끔↓,
#   글림 지표·생성 품질↓. PPL↓ ≠ 글림 품질↑ (평가지표 한계 교훈).
# → trunk baseline = v36(깨끗 vocab). v37은 데이터 스케일링 로그용, 채택 X. v38은 v36 위에 얹음.
#
# ============================================================
# ── v38 변경 사항 (생성 state rescale, 2026-06-22) ──
# ============================================================
# 배경: v36 decay 클램프(-0.001)는 초반 state 폭주는 100배 줄였으나 후반(step50+) 다시 1e10,
#   v37에선 3.5e12까지. decay만으론 wk/scale 별개 원인 못 잡음. (품질 무해지만 잠재 리스크)
# v38 목적: state 폭주를 생성 경로에서 직접 차단하되 v36 글림 품질 100% 보존.
#   EP2/장기생성 가기 전 안정화 선행.
# 핵심 원칙: rescale은 생성(step) + reference(_naive_forward)에만. 학습 forward(chunked)는 v36 그대로.
#   - 폭주는 생성 중(state-passing 120step 누적)만 발생. 학습은 chunk(SEQ256) state 리셋 → 안 폭주.
#   - 학습/평가 경로 미변경 → PPL/GahGap/RareEnt 비트 동일 보존. (단일 변수 = 생성 안정성)
# 변경 (state 갱신 직후 1블록):
#   scale = clamp(max(||new_a||, ||new_b||) / STATE_NORM_MAX, min=1.0)  # L2 norm 기준([STATE] 로그와 동일 단위)
#   new_a /= scale ; new_b /= scale   # a/b 동일 scale → out=(a+wk·v)/(b+wk) 비율 보존
# STATE_NORM_MAX = 1e12 (첫값). 정상 state(1e10~1e11) 무작동, 폭주(3.5e12)만 컷.
#   부족(hit 적고 state 여전 1e12+)하면 다음 1e10으로. 1e9는 첫수 아님(정상 state 손상 우려).
# verify: _verify_rwkv_step / _verify_rwkv_chunked_scan 둘 다 T=32 random → norm≪1e12 → rescale
#   무발동 → forward(미변경)와 일치 → PASS 유지. (cap 높아 짧은 시퀀스서 무작동)
# RESCALE hit 로깅: tm 모듈 버퍼(persistent=False) hits/max_scale. 생성 전 리셋 → 후 [RESCALE] 집계.
# 판정: ①PPL 6.77근처 유지 ②RareEnt/GahGap 유지·개선 ③state norm 1e12 이하 안정(폭주 step만 cap) ④생성 후반 주제점프↓.
#
# ============================================================
# ── v38 결과 요약 (2026-06-22, 채택) ──
# ============================================================
# 1e12 cap 작동(8/12 프롬프트 hits>0, 순간 2.5e13→1e12). 정상 state(설명문 4개 hits=0) 무손상 = 과공격 아님.
# 봄비 a/b=4.6e10 (v37 3.5e12 대비 76배↓) → v37 폭주는 본체 아니라 400M 오염 데이터 탓 입증.
# ★ 주제 점프 ⊥ state 폭주: 봄비/한글/교육 hits=0인데도 점프, 눈물(hits=3)은 응집 → 점프 원인은 state 아님.
# 채택: v38 = 보수적 안전 cap. baseline은 여전히 v36, EP2/장기생성 안전장치로 v38 얹음. STATE_NORM_MAX=1e12 고정.
#   (1e10 기각: 정상 state 1e10~1e11 상시 누름 = 장기기억 손상 + 점프도 못 고침. 트리거(hits0+1e12+) 미충족)
#
# ============================================================
# ── v39 변경 사항 (HL_MAX 장기 꼬리 ablation, 2026-06-22) ──
# ============================================================
# 동기: v38이 "주제 점프 ⊥ state 폭주" 증명 → 점프 원인은 decay 동역학/장기기억. state는 cap으로 잠금 완료.
#   DECAY-STATS: learned median decay 0.26~0.62(반감기 0.8~1.4토큰) = 중앙값 채널 즉시 망각, 장기채널 12~18%.
# 설계(클로드루미+코덱스루미+다다+라라 4자 합의): HL_MAX 1D ablation. POWER 동시변경 X(해석 오염).
#   3트랙: hlmax_128 / base_v38(256) / hlmax_512. POWER=2.0 동결.
#   128 양방향 필수: 512만이면 "긴 기억 부족"설만 테스트. 128이 "과거 잡음 과보존"설 반대편 찌름.
# ★ 핵심 함정(클로드루미 보강): HL_MAX는 median 거의 안 건드림(POWER=2.0이 채널을 HL_MIN쪽에 몰아서).
#   실측 init median_hl: 128→1.36 / 256→1.62 / 512→1.93 (±2배에 ±20%만). 꼬리 top10_hl는 40/71/124 (3배).
#   = 장기 꼬리 전용 ablation. median(범인 후보)은 이 축으로 못 건드림.
# ★ 무차이=decay 탈락 금지: 둘 다 무차이면 "HL_MAX축이 median 미접촉"이지 "decay 무관" 아님.
#   → init_decay median이 트랙간 동일함을 표로 확인하고 v40 POWER 직행(POWER 2.0→1.0이면 median 1.62→8.76 직격).
# 측정: 트랙별 init+learned decay 분포(median_hl/top10_hl/max_hl/>0.9/>0.99) 표에 박음(상쇄/미접촉 정량).
# 단일 변수: HL_MAX만. 데이터200M/시드/템플릿 고정 + decay 결정식(RNG무소비). 판정 1순위 DistB/ΔB-F.
# 코드 기반 = GLIM_38_COLAB.py 복사. apply_decay_spread(hl_max 인자) + 3트랙 루프 + decay_summary.
#
# ============================================================
# ── v39 결과 요약 (2026-06-23, 채택=HL_MAX 256 유지) ──
# ============================================================
# ★ U자. 256(=base) sweet spot. 양극단 반복 퇴화, 메커니즘 정반대:
#   128(꼬리 부족)=직전 단어 루프("고추"), 512(꼬리 과다)=주제 단어 고착("바위/돈"). RareEnt 128≈512(4.39), 256만 4.10.
# 맥락(ΔB-F/DistB)은 512 미세 best지만 차이 극미(비결정성급)+어휘고착 트레이드 → 안 채택. baseline 256 확정.
# decay: iMedHL 1.36/1.61/1.91(median 41% 변화), i>.99% 5.3/10.4/14.6%(꼬리 3배=HL_MAX가 장기채널 지배).
# ★ 트레이드오프 발견: 장기꼬리↑ = 먼 문맥↑ but 어휘 고착↑. → v40 POWER도 이 함정 주의.
#
# ============================================================
# ── v40 변경 사항 (POWER median ablation, 2026-06-23) ──
# ============================================================
# 동기: v39서 HL_MAX(꼬리)=256 포화 → 남은 레버 = median. POWER가 median 지배.
# 설계(클로드루미+코덱스루미+다다+라라 4자 합의): POWER 1D ablation. HL_MAX=256 고정(v39 sweet spot). POWER 2.0/1.5/1.0.
#   POWER↓ = median half-life↑. 실측 median(r=0.5): 2.0→1.62 / 1.5→3.27 / 1.0→8.76토큰 = median 직격(꼬리보다 광범위).
#   POWER=2.5(median 0.99)는 v39 128이 짧은쪽 파국 증명 → 제외. 0.75(median ~16)는 1.0 개선 시 v41 예비.
# ★ PPL 단독 채택 금지: v39서 512가 "맥락↑/RareEnt↓" 함정 보임. POWER는 median 광범위 장기화라 어휘고착 더 셀 수도.
#   판정 1순위 = RareEnt + 생성 단어고착/루프. DistB/ΔB-F는 참고(단독 채택 X). 2순위 PPL, 3순위 GahGap.
# 해석 분기: 1.5승=median 짧았음 / 1.0승=긴 중간기억(→v41 0.75) / 2.0승=decay축 종료(→데이터질/EP2/의미/비한글).
# BPC(ValCE/ln2) 상시로깅 시작 = 트랜스포머 scaling 비교 단위 축적([[project_glim_roadmap_v40plus]], v45 후 비교).
# 단일 변수: POWER만. 코드 기반 = GLIM_39_COLAB.py 복사. apply_decay_spread(power 인자) + V40_TRACKS.
#
# ============================================================
# ── 다음 실험 대기열 (v40 갱신) ──
# ============================================================
# 1. v40 (이 파일): POWER median ablation (2.0/1.5/1.0, HL_MAX=256 고정) ← 진행 중
# 2. v41: (1.0 개선 시) POWER 0.75 더 긴 median / (2.0 최적 시) decay 졸업 → 데이터질·EP2·의미평가·비한글
# 3. v45 후: 트랜스포머 scaling 비교 (BPC, 같은 데이터/compute 3~4점)
# 4. 데이터 질 개선: 양(400M=한계) 아니라 깨끗한 한국어 질. vocab 고정(char 화이트리스트 v34 기준).
# 5. probe 분석 / 오케스트라(병렬 탐색) / 가획 위치보존 인코딩(특허 실시예 후보)
#    (가획이 비트 삽입이라 raw Hamming상 ㄱ↔ㅋ(4)>ㄱ↔ㄴ(2). MLP 학습 복구 중 — substrate 개선 여지)
# ============================================================

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# NOTE: snntorch 제거 (v31 검증: LIF는 방해 요소, SNN 잔재 본체 정의에서 제외)

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    print("google.colab unavailable; skipping Drive mount.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ── 설정 ──
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
# v33 3트랙 체크포인트: glim33_depth_{1,2,3}_ep1.pt

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16

from contextlib import nullcontext
def autocast_ctx():
    if USE_AMP:
        return torch.amp.autocast(device_type='cuda', dtype=AMP_DTYPE)
    return nullcontext()

# ── 하이퍼파라미터 (v31 그대로 — 데이터/EP/모델 크기 변경 금지) ──
SEQ_LEN = 256             # v34 발견 3·4 수리: 64→256 (생성 ~130토큰을 학습창이 덮음)
BATCH_SIZE = 512          # 배치당 토큰 수 유지 (512×256 = 2048×64 = 131,072)
TRAIN_STRIDE = 4          # GLIM2-03: glim2_01 base와 동일 regime (50M, ~22k step)
EPOCHS = 1                # GLIM 본체 EP1
LR = 8e-4
HIDDEN = 512
N_LAYERS = 6
# LIF_BETA 상수 제거 — 본체에서 LIF 완전 제거 (v31 검증)
CORPUS_CHARS = 200_000_000  # GLIM2-03: vocab 레퍼런스(200M)만. 학습은 50M.
MAX_GRAD_NORM = 1.0
USE_COMPILE = True
SEED = 42
TRAIN_RNG_SEED = SEED + 1000
GEN_RNG_SEED = SEED + 2000

# ── GLIM2-03 설정 ──
VOCAB_CHARS = 200_000_000
DATA_CHARS_FIXED = 50_000_000
DATA_TRACKS = [("bin50M", DATA_CHARS_FIXED)]      # 공통 val 계산용
# ── GLIM2-05 트랙: (이름, 자모 분해 방식) ──
JAMO_TRACKS = [
    ("jamo_indep", "indep"),
    ("jamo_chain", "chain"),
]
E_JAMO = 16                              # chain 조건 임베딩 차원
BASE01_CKPT_NAME = 'glim2_01_base.pt'    # float 기준선 (동일 regime, 수입)
OOV_HEALTH_LINE = 0.005                  # 생성 OOV 방출률 건강선
DIVERGE_DELTA = 0.3
DIVERGE_PATIENCE = 2
MLP_DEPTH = 1             # v33 확정 — 본체 MLP 1층

# ── decay spread 초기화 (발견 1 수리) ──
# 기존: 전 채널 w=-0.5 → decay 0.607, 반감기 1.4토큰 (장기기억 채널 0개)
# 변경: 채널별 반감기 로그 스프레드. hl_i = HL_MIN·(HL_MAX/HL_MIN)^(r_i^POWER), w_i = -ln2/hl_i
# 프로필 (POWER=2.0, HL 0.3~256): median ~1.6토큰 단기 위주 + decay>0.9 채널 ~32% + >0.99 ~10%
# 파라미터화 exp(clamp(w,max=0))는 그대로 — 초기값만 변경 (RNG 소비 없음).
DECAY_HL_MIN = 0.3        # 최단 반감기 (토큰)
DECAY_HL_MAX = 256.0      # 최장 반감기 (토큰) — 학습창(SEQ_LEN)과 동일
DECAY_HL_POWER = 2.0      # >1 → 단기 채널 위주 + 장기 꼬리
# v36: decay 상한 클램프 (state 폭주 차단 — 단일 변수).
# max=0이면 exp(0)=decay 1.0 → 과거 무한누적 → 생성 시 state a/b 1e11 폭주(v35 관찰).
# max=-0.001 → decay≤0.999. 장기기억 거의 보존하며 무한누적만 차단.
DECAY_W_MAX = -0.001

# ── 트랙 공통 시드 (v33의 +depth offset 제거) ──
# 시드 자체는 v33 depth_1과 동일하지만 SEQ/stride가 바뀌어 v33 수치와 직접 비교 불가.
# in-file 기준선 = base 트랙. v33 ref 행은 참고용 (64창 기준).
TRACK_TRAIN_SEED = TRAIN_RNG_SEED + 1   # = 1043
TRACK_GEN_SEED = GEN_RNG_SEED + 1       # = 2043

# ── 거리별 예측력 측정 (발견 1 검증 메트릭) ──
DIST_PRED_BATCHES = 8                   # 검증셋 8배치 (전 트랙 동일 시퀀스, 고정 시드)
DIST_PRED_RNG_SEED = SEED + 5000

# ── 정규화 (v31 동일) ──
DROPOUT = 0.1
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1
WARMUP_STEPS = 500

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 2048   # v34: 창 4배 → 윈도우 수 1/4 (토큰 수 기준 v33과 동일)
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40
RWKV_SCAN_CHUNK = 8
STATE_PASSING_GEN = True
GEN_COMPARE_STATELESS = False
GEN_LOG_STATE_NORMS = True
STATE_NORM_LOG_STEPS = (0, 1, 5, 10, 20, 50, 100)
STATE_NORM_LOG_PROMPT_LIMIT = 2
# v38: 생성 state rescale. new_a/new_b를 동일 scale로 나눠 폭주 차단(a/b 비율 보존).
# 정상 state(1e10~1e11) 무작동, 폭주(v37 3.5e12)만 컷. 학습 forward(chunked)는 호출 안 함.
STATE_NORM_MAX = 1e12
GEN_LOG_RESCALE = True   # 생성당 [RESCALE] hits/max_scale 집계 출력

# ── Native 메트릭 설정 ──
RARE_TOKEN_FREQ_THRESHOLD = 5     # <5회 출현 음절을 rare로 분류
RARE_TOKEN_SAMPLE_SIZE = 100      # rare 음절 100개 샘플링
RARE_TOKEN_RNG_SEED = SEED + 3000
NATIVE_PAIR_RNG_SEED = SEED + 4000

PROMPTS = [
    # ── 시/문학 ──
    "봄비가 내리는 저녁",
    "창문에 맺힌 물방울이",
    # ── 일상/대화 ──
    "오늘 아침에 일어나니",
    "엄마가 전화를 걸어왔다",
    # ── 설명/지식 ──
    "한글은 세종대왕이 만든",
    "인공지능이란 컴퓨터가",
    # ── 감정/심리 ──
    "사랑한다는 말을 하지 못해",
    "눈물이 멈추지 않았다",
    # ── 서사/이야기 ──
    "서울의 새벽 지하철은",
    "옛날 옛적에 한 소년이",
    # ── 논리/주장 ──
    "교육이 중요한 이유는",
    "환경을 보호하기 위해서는",
]


# ============================================================
# [SECTION 1] GLIM ENCODER — 58비트 구조 정보 추출
# ============================================================
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

CONSONANT_BITS = {
    'ㄱ':'1011', 'ㄲ':'10111011', 'ㄴ':'1110', 'ㄷ':'101110', 'ㄸ':'101110101110',
    'ㄹ':'1011101110', 'ㅁ':'11101110', 'ㅂ':'11111010', 'ㅃ':'1111101011111010',
    'ㅅ':'1111', 'ㅆ':'11111111', 'ㅇ':'0', 'ㅈ':'101111', 'ㅉ':'101111101111',
    'ㅊ':'11101111', 'ㅋ':'101011', 'ㅌ':'10111010', 'ㅍ':'10111110', 'ㅎ':'11100'
}

VOWEL_BITS = {
    'ㅏ':'1111', 'ㅐ':'111111', 'ㅑ':'11111111', 'ㅒ':'1111111111',
    'ㅓ':'1110', 'ㅔ':'111011', 'ㅕ':'11101110', 'ㅖ':'1110111011',
    'ㅗ':'1000', 'ㅘ':'10001111', 'ㅙ':'1000111111', 'ㅚ':'100011',
    'ㅛ':'10001000', 'ㅜ':'1001', 'ㅝ':'10011110', 'ㅞ':'1001111011',
    'ㅟ':'100111', 'ㅠ':'10011001', 'ㅡ':'10', 'ㅢ':'1011', 'ㅣ':'11'
}

COMPOUND_JONG_BITS = {
    'ㄳ': CONSONANT_BITS['ㄱ'] + CONSONANT_BITS['ㅅ'],
    'ㄵ': CONSONANT_BITS['ㄴ'] + CONSONANT_BITS['ㅈ'],
    'ㄶ': CONSONANT_BITS['ㄴ'] + CONSONANT_BITS['ㅎ'],
    'ㄺ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㄱ'],
    'ㄻ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅁ'],
    'ㄼ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅂ'],
    'ㄽ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅅ'],
    'ㄾ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅌ'],
    'ㄿ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅍ'],
    'ㅀ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅎ'],
    'ㅄ': CONSONANT_BITS['ㅂ'] + CONSONANT_BITS['ㅅ'],
}

CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
TOTAL_BITS = CHO_LEN_B + CHO_SLOT + JUNG_LEN_B + JUNG_SLOT + JONG_LEN_B + JONG_SLOT  # 58

def _int2b(n, w):
    return format(n, f'0{w}b')

def _pad(s, w):
    return s.ljust(w, '0')

def _get_con_bits(jamo):
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return ''

def encode_syllable_58bit(char):
    """한글 음절 → 58비트 float 텐서"""
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho_i = code // (21 * 28)
    jung_i = (code % (21 * 28)) // 28
    jong_i = code % 28
    cho = CHOSUNG_LIST[cho_i]
    jung = JUNGSUNG_LIST[jung_i]
    jong = JONGSUNG_LIST[jong_i]
    cb = CONSONANT_BITS[cho]
    jb = VOWEL_BITS[jung]
    jjb = _get_con_bits(jong) if jong else ""
    bits_str = (_int2b(len(cb), CHO_LEN_B) + _pad(cb, CHO_SLOT) +
                _int2b(len(jb), JUNG_LEN_B) + _pad(jb, JUNG_SLOT) +
                _int2b(len(jjb), JONG_LEN_B) + _pad(jjb, JONG_SLOT))
    return [float(b) for b in bits_str]


NONHANGUL_CODEPOINT_BITS = 21  # 유니코드 전 영역 (max 0x10FFFF) 표현 가능

def encode_nonhangul_58bit(char):
    """비한글 1문자 → 58비트 (v34 발견 2 수리).

    한글 음절은 초성 길이 프리픽스가 최소 00001 → 프리픽스 00000은 한글에서
    절대 등장 불가. 이를 비한글 마커로 쓰고 코드포인트 21비트를 뒤에 직접 인코딩.
    공백/마침표/쉼표/따옴표가 입력 차원에서 서로 구분됨 (룩업 없는 계산식 유지).
    """
    cp = ord(char)
    if cp > 0x10FFFF:
        return None
    bits_str = ('0' * CHO_LEN_B
                + _int2b(cp, NONHANGUL_CODEPOINT_BITS)
                + '0' * (TOTAL_BITS - CHO_LEN_B - NONHANGUL_CODEPOINT_BITS))
    return [float(b) for b in bits_str]


# ============================================================
# [SECTION 2] 글림식 구조 피처 테이블 구축 (58비트 고정)
# ============================================================
# v32: 본체 = 58비트만 사용 (v31 기준: 부가 채널 71d-58d는 substrate 신호 추가 약함)
# build_struct_feature(char) → 58 float
# build_struct_table(char2idx) → (V, 58) tensor

STRUCT_DIM = 58

def build_struct_feature(char, nonhangul_mode=False):
    """문자 → 58차원 구조 피처 벡터.

    한글: 58비트 그대로 (v33 동일).
    비한글: nonhangul_mode=True면 코드포인트 인코딩(v34 발견 2 수리),
            False면 0벡터(v33 동작 그대로 — base/decay_spread 트랙용).
    <UNK> 등 다문자 토큰은 항상 0벡터.
    """
    feat = [0.0] * STRUCT_DIM

    if len(char) == 1 and '가' <= char <= '힣':
        bits = encode_syllable_58bit(char)
        if bits is not None:
            feat[0:58] = bits
        return feat

    if nonhangul_mode and len(char) == 1:
        bits = encode_nonhangul_58bit(char)
        if bits is not None:
            feat[0:58] = bits
    return feat


def build_struct_table(char2idx, nonhangul_mode=False):
    """vocab 전체의 구조 피처 테이블 (V, 58)."""
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    table = torch.zeros(V, STRUCT_DIM, dtype=torch.float32)
    for idx in range(V):
        char = idx2char.get(idx, '')
        feat = build_struct_feature(char, nonhangul_mode=nonhangul_mode)
        table[idx] = torch.tensor(feat, dtype=torch.float32)
    nonzero = (table.abs().sum(dim=1) > 0).sum().item()
    print(f"[STRUCT] table built: V={V}, dim={STRUCT_DIM}, "
          f"nonzero_rows={nonzero}, nonhangul_mode={nonhangul_mode}")
    return table


# ============================================================
# [SECTION 4] 글림식 임베딩 네트워크 (MLP 1층 — v33에서 확정)
# ============================================================
# depth=1 (0 hidden): Linear(58→HIDDEN) → LayerNorm → Dropout
# v33 ablation 결과: 의미는 선형 분리 가능 → 1층 확정. 2/3층 가지 제거(v35).

class GLIMStructEmbedding(nn.Module):
    """GLIM 구조 피처 → 학습된 임베딩 벡터.

    일반 임베딩: ID → 룩업 → 벡터 (구조 무관)
    글림식 임베딩: 구조 피처 → 네트워크 → 벡터 (구조가 입력)
    """
    def __init__(self, struct_table, depth=1):
        super().__init__()
        self.register_buffer('struct_table', struct_table)  # (V, 58)
        struct_dim = struct_table.shape[1]
        self.struct_dim = struct_dim
        self.depth = depth  # v35: 1 고정 (v33에서 MLP 1층 확정)

        # depth=1 (0 hidden) — 의미는 선형 분리 가능 (v33 결론)
        self.net = nn.Sequential(
            nn.Linear(struct_dim, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(DROPOUT),
        )

    def forward(self, char_ids):
        """char_ids: (B, T) → (B, T, HIDDEN)"""
        feats = self.struct_table[char_ids]  # (B, T, 58)
        return self.net(feats)               # (B, T, HIDDEN)


# ============================================================
# [SECTION 5] RWKV 모델 (LIF 제거 — GLIM 본체)
# ============================================================
class RWKVTimeMixing(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.chunk_size = max(1, RWKV_SCAN_CHUNK)
        # v38: 생성 state rescale hit 카운터. persistent=False → state_dict/템플릿 비트 무관.
        self.register_buffer("rescale_hits", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("rescale_max_scale", torch.ones((), dtype=torch.float32), persistent=False)

    @staticmethod
    def _parallel_decay_scan(state, updates, decay):
        """한 chunk 안의 RWKV recurrence를 GPU 병렬 스캔으로 계산."""
        _, chunk_len, dim = updates.shape
        if chunk_len == 0:
            return updates, state

        device = updates.device
        dtype = updates.dtype
        steps = torch.arange(chunk_len, device=device, dtype=dtype)
        decay_view = decay.view(1, 1, dim)

        step_delta = steps.view(chunk_len, 1) - steps.view(1, chunk_len) - 1
        valid = (step_delta >= 0).unsqueeze(-1)
        local_kernel = torch.pow(decay_view, step_delta.clamp_min(0).to(dtype).unsqueeze(-1))
        local_kernel = torch.where(valid, local_kernel, torch.zeros_like(local_kernel))
        local_prev = torch.einsum("bid,jid->bjd", updates, local_kernel)

        state_scale = torch.pow(decay_view, steps.view(1, chunk_len, 1))
        state_before = state.unsqueeze(1) * state_scale + local_prev

        tail_scale = torch.pow(decay_view, (chunk_len - 1 - steps).view(1, chunk_len, 1))
        state_end = state * torch.pow(decay, chunk_len).view(1, dim) + torch.sum(updates * tail_scale, dim=1)
        return state_before, state_end

    def _apply_state_rescale(self, new_a, new_b):
        """v38: 생성 state 폭주 차단. new_a/new_b를 동일 scale로 나눠 a/b 순간비율 보존.
        scale = clamp(max(||new_a||, ||new_b||) / STATE_NORM_MAX, min=1.0).
        cap 기준 = L2 norm(dim=-1) — [STATE] 로그·v37 3.5e12와 동일 단위 (amax 아님: 512차원서
        norm은 amax의 최대 √512≈22.6배 → amax cap이면 norm 폭주 그대로 통과. 단위 일치 필수).
        정상 state(norm<=STATE_NORM_MAX)는 scale=1 → 무작동. 학습 forward()는 호출 안 함(=v36).
        생성 step + reference _naive_forward만 호출 (일관). hits/max_scale 버퍼에 누적."""
        a_norm = new_a.float().norm(dim=-1, keepdim=True)
        b_norm = new_b.float().norm(dim=-1, keepdim=True)
        scale = torch.clamp(torch.maximum(a_norm, b_norm) / STATE_NORM_MAX, min=1.0)
        new_a = new_a / scale.to(new_a.dtype)
        new_b = new_b / scale.to(new_b.dtype)
        # hit 로깅 (CPU 동기화 없이 누적): scale>1인 row 수 + 최대 scale
        self.rescale_hits += (scale > 1.0).sum().to(self.rescale_hits.dtype)
        self.rescale_max_scale = torch.maximum(self.rescale_max_scale, scale.amax().float())
        return new_a, new_b

    def _naive_forward(self, x):
        """수치 검증용 reference implementation."""
        B, T, D = x.shape
        xp = torch.zeros_like(x)
        xp[:, 1:] = x[:, :-1]

        mr = torch.sigmoid(self.mu_r)
        mk = torch.sigmoid(self.mu_k)
        mv = torch.sigmoid(self.mu_v)

        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * xp))
        k = self.W_k(mk * x + (1 - mk) * xp)
        v = self.W_v(mv * x + (1 - mv) * xp)

        a = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        b = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        out = torch.zeros_like(x)
        w_decay = torch.exp(torch.clamp(self.w, max=DECAY_W_MAX)).to(dtype=x.dtype)

        for t in range(T):
            wk = torch.exp(torch.clamp(self.w + k[:, t, :], max=30.0)).to(dtype=x.dtype)
            out[:, t, :] = (a + wk * v[:, t, :]) / (b + wk + 1e-8)
            a = w_decay * a + wk * v[:, t, :]
            b = w_decay * b + wk
            a, b = self._apply_state_rescale(a, b)  # v38: step과 동일 (reference 일관)

        return self.W_o(r * out)

    def step(self, x_t, state=None):
        """생성용 recurrent step. x_t: (B, D)"""
        work_dtype = torch.float32 if x_t.dtype in (torch.float16, torch.bfloat16) else x_t.dtype
        x_work = x_t.to(dtype=work_dtype)
        w_work = self.w.to(dtype=work_dtype)

        if state is None:
            prev_x = torch.zeros_like(x_work)
            a = torch.zeros_like(x_work)
            b = torch.zeros_like(x_work)
        else:
            prev_x, a, b = state

        mr = torch.sigmoid(self.mu_r).to(dtype=work_dtype)
        mk = torch.sigmoid(self.mu_k).to(dtype=work_dtype)
        mv = torch.sigmoid(self.mu_v).to(dtype=work_dtype)

        r = torch.sigmoid(self.W_r((mr * x_work + (1 - mr) * prev_x).to(dtype=x_t.dtype))).to(dtype=work_dtype)
        k = self.W_k((mk * x_work + (1 - mk) * prev_x).to(dtype=x_t.dtype)).to(dtype=work_dtype)
        v = self.W_v((mv * x_work + (1 - mv) * prev_x).to(dtype=x_t.dtype)).to(dtype=work_dtype)

        wk = torch.exp(torch.clamp(w_work.view(1, -1) + k, max=30.0))
        out = (a + wk * v) / (b + wk + 1e-8)

        w_decay = torch.exp(torch.clamp(w_work, max=DECAY_W_MAX)).view(1, -1)
        new_a = w_decay * a + wk * v
        new_b = w_decay * b + wk
        new_a, new_b = self._apply_state_rescale(new_a, new_b)  # v38: 폭주 차단 (생성 경로만)
        y = self.W_o((r * out).to(dtype=x_t.dtype))
        return y, (x_work, new_a, new_b)

    def forward(self, x):
        B, T, D = x.shape
        xp = torch.zeros_like(x)
        xp[:, 1:] = x[:, :-1]

        mr = torch.sigmoid(self.mu_r)
        mk = torch.sigmoid(self.mu_k)
        mv = torch.sigmoid(self.mu_v)

        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * xp))
        k = self.W_k(mk * x + (1 - mk) * xp)
        v = self.W_v(mv * x + (1 - mv) * xp)

        work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        decay = torch.exp(torch.clamp(self.w, max=DECAY_W_MAX)).to(dtype=work_dtype)
        wk = torch.exp(torch.clamp(self.w.to(dtype=work_dtype).view(1, 1, D) + k.to(dtype=work_dtype), max=30.0))
        wkv_updates = wk * v.to(dtype=work_dtype)
        norm_updates = wk

        a = torch.zeros(B, D, device=x.device, dtype=work_dtype)
        b = torch.zeros(B, D, device=x.device, dtype=work_dtype)
        out = torch.empty(B, T, D, device=x.device, dtype=work_dtype)

        for start in range(0, T, self.chunk_size):
            end = min(start + self.chunk_size, T)
            wkv_chunk = wkv_updates[:, start:end, :]
            norm_chunk = norm_updates[:, start:end, :]

            a_before, a = self._parallel_decay_scan(a, wkv_chunk, decay)
            b_before, b = self._parallel_decay_scan(b, norm_chunk, decay)
            out[:, start:end, :] = (a_before + wkv_chunk) / (b_before + norm_chunk + 1e-8)

        return self.W_o((r.to(dtype=work_dtype) * out).to(dtype=x.dtype))


class RWKVBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(dim * 4, dim),
        )
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        x = x + self.drop(self.tm(self.ln1(x)))
        x = x + self.drop(self.cm(self.ln2(x)))
        return x

    def step(self, x_t, state=None):
        tm_state = None if state is None else state
        tm_out, tm_state = self.tm.step(self.ln1(x_t), tm_state)
        x_t = x_t + self.drop(tm_out)
        x_t = x_t + self.drop(self.cm(self.ln2(x_t)))
        return x_t, tm_state


def apply_decay_spread(model, hl_max=DECAY_HL_MAX, power=DECAY_HL_POWER):
    """RWKV 채널별 decay 스프레드 초기화 (v34 발견 1 수리).

    기존: 전 채널 w=-0.5 (decay 0.607, 반감기 1.4토큰) — 장기기억 채널 0개.
    변경: 반감기 로그 스프레드 (HL_MIN~hl_max 토큰, power 곡선). w_i = -ln2/hl_i.
    결정식(RNG 소비 없음) → 다른 가중치는 템플릿과 비트 동일 유지.
    파라미터화 exp(clamp(w, max=0))는 그대로 — _verify_* 검증도 그대로 통과.
    전 레이어 동일 스프레드 (변수 1개 원칙 — 레이어별 변화는 후속).
    v39: hl_max 트랙별(128/256/512) → 장기 꼬리만 이동(median 거의 불변).
    v40: power 트랙별(2.0/1.5/1.0), hl_max=256 고정. power↓ = median half-life↑ (r^power 곡률).
         median(r=0.5): power 2.0→1.62 / 1.5→3.27 / 1.0→8.76토큰 = median 직격(꼬리보다 광범위).
    """
    with torch.no_grad():
        for block in model.blocks:
            w = block.tm.w
            dim = w.shape[0]
            r = torch.arange(dim, dtype=torch.float32, device=w.device) / max(1, dim - 1)
            hl = DECAY_HL_MIN * (hl_max / DECAY_HL_MIN) ** (r ** power)
            w.copy_(-math.log(2.0) / hl)
    d_min = math.exp(-math.log(2.0) / DECAY_HL_MIN)
    d_max = math.exp(-math.log(2.0) / hl_max)
    print(f"[DECAY-SPREAD] half-life {DECAY_HL_MIN}~{hl_max} tok "
          f"(decay {d_min:.3f}~{d_max:.4f}), power={power}")


def report_decay_stats(blocks_w, label):
    """레이어별 decay 분포 리포트 (학습 전/후 비교용).

    decay>0.9 (반감기>6.6토큰) 채널 비율 = 장기기억 용량의 proxy.
    blocks_w: [(layer_idx, w_tensor)] 리스트.
    """
    print(f"[DECAY-STATS] {label}")
    for li, w in blocks_w:
        decay = torch.exp(torch.clamp(w.detach().float().cpu(), max=DECAY_W_MAX))
        frac09 = (decay > 0.9).float().mean().item()
        frac099 = (decay > 0.99).float().mean().item()
        print(f"  L{li}: decay min={decay.min():.4f} med={decay.median():.4f} "
              f"max={decay.max():.4f} | >0.9: {frac09*100:.1f}% | >0.99: {frac099*100:.1f}%")


def decay_summary(blocks_w):
    """전 레이어 채널 통합 decay 분포 요약 (결과 dict/표용 스칼라).
    v39: HL_MAX가 median을 실제로 안 움직였는지 정량화. 무차이 결과 해석의 방어선
         (median 미접촉이면 'decay 탈락' 아니라 'HL_MAX축이 범인 미접촉' → v40 POWER).
    hl = 반감기(토큰) = -ln2/w_clamped. decay = exp(w_clamped)."""
    ws = torch.cat([w.detach().float().cpu().reshape(-1) for _, w in blocks_w])
    w_clamped = torch.clamp(ws, max=DECAY_W_MAX)
    decay = torch.exp(w_clamped)
    hl = -math.log(2.0) / w_clamped   # w<0 → hl>0
    return {
        'median_hl': hl.median().item(),
        'top10_hl': torch.quantile(hl, 0.9).item(),   # 상위 10% 장기 채널 반감기
        'max_hl': hl.max().item(),
        'median_decay': decay.median().item(),
        'max_decay': decay.max().item(),
        'gt09': (decay > 0.9).float().mean().item(),
        'gt099': (decay > 0.99).float().mean().item(),
    }


def model_blocks_w(model):
    return [(li, block.tm.w) for li, block in enumerate(model.blocks)]


def state_dict_blocks_w(state):
    out = []
    li = 0
    while f'blocks.{li}.tm.w' in state:
        out.append((li, state[f'blocks.{li}.tm.w']))
        li += 1
    return out


class GLIM34Model(nn.Module):
    """v34 GLIM 본체. 58비트 + no LIF + MLP 1층 + RWKV 6L.

    데이터 흐름:
    char_ids → glim_emb (58 → HIDDEN, 1층 선형 사영 — v33 확정)
            → RWKV 6층
            → LM Head → logits

    v34 트랙 변수는 모델 구조 밖 (w 초기값 / struct_table 내용)이라
    클래스는 v33과 동일. depth 인자는 호환 유지용 (본체 기본 1).
    """
    def __init__(self, vocab_size, struct_table, depth):
        super().__init__()

        # 글림식 임베딩 (58비트 → depth=1/2/3 MLP → HIDDEN)
        self.glim_emb = GLIMStructEmbedding(struct_table, depth=depth)

        # RWKV 블록
        self.blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])

        # LM Head
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, char_ids):
        """
        char_ids: (B, T) — 음절 ID 시퀀스
        return: (B, T, V) — logits
        """
        # 글림식 임베딩 (LIF 없음, 직접 RWKV로)
        h = self.glim_emb(char_ids)  # (B, T, HIDDEN)

        # RWKV
        for block in self.blocks:
            h = block(h)

        return self.head(h)

    def step_token(self, char_ids, rwkv_states=None):
        """생성용 1-token step. char_ids: (B, 1) (LIF 없음 — lif_mem 인자 제거)"""
        x_t = self.glim_emb(char_ids).squeeze(1)  # (B, HIDDEN)

        if rwkv_states is None:
            rwkv_states = [None] * len(self.blocks)

        new_states = []
        for block, block_state in zip(self.blocks, rwkv_states):
            x_t, next_state = block.step(x_t, block_state)
            new_states.append(next_state)

        logits = self.head(x_t)
        return logits, new_states


class BinLinear(nn.Linear):
    """XNOR-Net식 가중치 이진화 Linear (BWN 단계).

    forward: W_b = α·sign(W), α = 행별 |W| 평균(detach) — 추론 시 1비트 행렬 +
    행별 스케일로 저장 가능. backward: STE로 latent float W에 identity 통과.
    bias/활성 float 유지. 활성 이진화는 04+."""
    def forward(self, x):
        w = self.weight
        alpha = w.abs().mean(dim=1, keepdim=True).detach()
        w_b = alpha * torch.sign(w)
        w_b = torch.where(w_b == 0, alpha, w_b)     # sign(0) 방어
        w_ste = (w_b - w).detach() + w
        return F.linear(x, w_ste, self.bias)


class BinAct(nn.Module):
    """활성 이진화 (XNOR-Net식). α·sign(x), α = 토큰별 |x| 평균(detach).

    STE는 clipped 표준형: 그래디언트는 |x|≤1 구간만 통과 (hardtanh 근사).
    LN 출력 뒤에만 배치할 것 — 평균 0 근처 신호에서만 sign이 정보 보존."""
    def forward(self, x):
        alpha = x.abs().mean(dim=-1, keepdim=True).detach()
        s_ = torch.sign(x)
        s_ = torch.where(s_ == 0, torch.ones_like(s_), s_)
        xc = torch.clamp(x, -1.0, 1.0)
        return alpha * ((s_ - xc).detach() + xc)


@torch.no_grad()
def _verify_block_step(model_to_check, label=""):
    """이진화 래핑 이후 블록 레벨 forward(병렬) vs step(재귀) 등가 검사.

    기존 verify는 tm 내부 전용이라 ln1/ln2 래핑(BinAct)이 시야 밖 —
    이 검사가 BinAct(+sandwich의 BinLinear)를 두 경로에서 실제로 통과시킨다."""
    blk = model_to_check.blocks[0]
    was_train = blk.training
    blk.eval()
    torch.manual_seed(0)
    x = torch.randn(2, 32, HIDDEN, device=DEVICE, dtype=torch.float32)
    y_full = blk(x)
    state = None
    y_step = torch.zeros_like(y_full)
    for t in range(32):
        y_t, state = blk.step(x[:, t, :], state)
        y_step[:, t, :] = y_t
    err = (y_full - y_step).abs().max().item()
    print(f"[VERIFY-BLOCK{label}] forward vs step max_err={err:.2e}")
    assert err < 1e-3, (
        "이진화 후 블록 forward/step 불일치 — 학습/생성 경로가 갈라짐. 학습 중단.")
    if was_train:
        blk.train()


def binarize_activations(model, act_region):
    """LN 래핑으로 활성 이진화 지점 삽입. forward/step 경로 자동 일치."""
    n_wrap = 0
    for block in model.blocks:
        if act_region in ('ln1', 'both'):
            block.ln1 = nn.Sequential(block.ln1, BinAct())
            n_wrap += 1
        if act_region in ('ln2', 'both'):
            block.ln2 = nn.Sequential(block.ln2, BinAct())
            n_wrap += 1
    return n_wrap


def _bin_filter(region):
    def f(full_name):
        if region == 'glim_emb':
            return full_name.startswith('glim_emb.')
        if region == 'head':
            return full_name == 'head'
        if region == 'tm':
            return '.tm.W_' in full_name
        if region == 'cm':
            return '.cm.' in full_name
        if region == 'all':
            return (full_name.startswith('glim_emb.') or full_name == 'head'
                    or '.tm.W_' in full_name or '.cm.' in full_name)
        return False
    return f


def binarize_linears(model, region):
    """선택 부위 nn.Linear → BinLinear 교체 (weight/bias 텐서 공유).
    반드시 템플릿/decay 적용 후 호출 — 초기값 보존."""
    filt = _bin_filter(region)
    n_conv, n_params = 0, 0
    for name, mod in model.named_modules():
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if (isinstance(child, nn.Linear) and not isinstance(child, BinLinear)
                    and filt(full)):
                bl = BinLinear(child.in_features, child.out_features,
                               bias=child.bias is not None)
                bl.weight = child.weight
                if child.bias is not None:
                    bl.bias = child.bias
                setattr(mod, cname, bl)
                n_conv += 1
                n_params += child.weight.numel()
    return n_conv, n_params


# ============================================================
# [SECTION 6] LOSS 함수
# ============================================================
def compute_ce(logits, targets, label_smoothing=0.0):
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        label_smoothing=label_smoothing,
    )

def compute_hamming_penalty(logits, targets, hamming_matrix):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    probs = torch.softmax(flat_logits.float(), dim=-1)
    h_rows = hamming_matrix[flat_targets]
    penalty = (probs * h_rows).sum(-1)
    return penalty.mean()


# ============================================================
# [SECTION 7] 데이터 로드 & 전처리
# ============================================================
print(f"[DEVICE] {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

assert os.path.exists(CORPUS_PATH), f"'{CORPUS_PATH}' not found!"
with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text_full = f.read(CORPUS_CHARS)

if len(text_full) < max(chars_n for _, chars_n in DATA_TRACKS):
    print(f"[WARN] corpus shorter than requested max track: len={len(text_full):,}")

# v43: fixed vocab. Build char2idx from the 200M reference slice, not from each data track.
vocab_text = text_full[:min(VOCAB_CHARS, len(text_full))]
chars = sorted(set(vocab_text))
char2idx = {c: i + 1 for i, c in enumerate(chars)}
char2idx['<UNK>'] = 0
idx2char = {v: k for k, v in char2idx.items()}
VOCAB_SIZE = len(char2idx)
del vocab_text

# 구조 피처 테이블 — 두 버전 (v34 ablation)
struct_table_nonhangul = build_struct_table(char2idx, nonhangul_mode=True).to(DEVICE)  # 비한글 인코딩 (v34 both 본체)

# ID 배열 — fixed vocab 밖 문자는 <UNK>로 매핑한다.
text_ids_full = np.fromiter(
    (char2idx.get(c, 0) for c in text_full),
    dtype=np.int64,
    count=len(text_full),
)
del text_full

# These globals are activated per data track by activate_data_track().
train_ids = None
val_ids = None
train_starts = None
val_starts = None
RARE_TOKEN_IDS = None
TRAIN_TOKEN_FREQ = None
RARE_TOKEN_MODE = None
ACTIVE_TRACK_INFO = None
n_batches = 0
total_steps = 0

def is_hangul_syllable(ch):
    return len(ch) == 1 and '가' <= ch <= '힣'


def build_rare_token_pool(train_ids_arr, idx2char_map):
    """Train split 기준 rare/OOV 후보를 한 번만 계산한다.

    <5회 후보가 없으면 bottom-frequency 한글 음절 100개로 fallback한다.
    후보 없음=entropy 0 같은 잘못된 해석을 막기 위한 장치다.
    """
    train_freq = np.bincount(train_ids_arr, minlength=VOCAB_SIZE)
    hangul_ids = np.array(
        [tid for tid, ch in idx2char_map.items() if is_hangul_syllable(ch)],
        dtype=np.int64,
    )
    if hangul_ids.size == 0:
        print("[RARE-POOL] no Hangul syllables in vocab.")
        return np.array([], dtype=np.int64), train_freq, "none"

    rare_ids = hangul_ids[train_freq[hangul_ids] < RARE_TOKEN_FREQ_THRESHOLD]
    if rare_ids.size > 0:
        mode = f"train_freq<{RARE_TOKEN_FREQ_THRESHOLD}"
        pool = rare_ids
    else:
        order = np.argsort(train_freq[hangul_ids], kind="stable")
        pool_n = min(RARE_TOKEN_SAMPLE_SIZE, hangul_ids.size)
        pool = hangul_ids[order[:pool_n]]
        mode = f"bottom{pool_n}_train_freq"

    freqs = train_freq[pool] if pool.size else np.array([], dtype=np.int64)
    min_freq = int(freqs.min()) if freqs.size else -1
    max_freq = int(freqs.max()) if freqs.size else -1
    print(
        f"[RARE-POOL] mode={mode} | candidates={pool.size} | "
        f"freq_range=[{min_freq}, {max_freq}]"
    )
    return pool.astype(np.int64), train_freq, mode


# ============================================================
# v43-fix (2026-07-05): 전 트랙 공통 val + 고정 RARE 풀
# ------------------------------------------------------------
# [버그] 원래 activate_data_track은 각 prefix의 마지막 10%를 val로 잘랐다
#   (split_pos = len*0.9). 스케일링 커브의 x축(데이터량)이 커질수록 val 구간이
#   코퍼스 뒷쪽(v37서 번역체/오염 확인)으로 이동 → x축마다 y축 잣대가 바뀜.
#   BPC 커브 끝점이 "스케일 포화"인지 "val 분포 오염"인지 구분 불가 = 실험 무효.
#   헤더의 "fixed eval"도 거짓이었음(vocab만 고정됐고 eval은 트랙별).
#   RARE 풀·DistF/Mid/Back(measure_distance_predictability)도 트랙별 val 기반이라
#   같은 병에 전염 → 767줄 "전 트랙 동일 시퀀스" 주석도 거짓이었음.
# [수리] ① val = 가장 작은 트랙(50M)의 마지막 10%(45~50M, 코퍼스 앞쪽=상대적 청정)를
#   전역 동결. 전 트랙이 동일 구간에서 평가 → ValCE/BPC/Dist 트랙간 직접 비교 성립.
#   ② train은 물리적으로 자르지 않고, 공통 val 구간을 건드리는 윈도우 시작점만 제외
#   (400M 배열 concat 회피 = 메모리 안전, train/val 토큰 누수 0).
#   ③ RARE 풀은 200M reference 빈도로 한 번만 정의 → "어느 음절이 rare냐"가 트랙마다
#   안 바뀜(전 트랙 동일 음절 집합에 대한 자신감 비교).
VAL_SPLIT_FRAC = 0.10
_smallest_track = min(chars_n for _, chars_n in DATA_TRACKS)
_smallest_avail = min(_smallest_track, len(text_ids_full))
COMMON_VAL_START = int(_smallest_avail * (1.0 - VAL_SPLIT_FRAC))
COMMON_VAL_END = int(_smallest_avail)
COMMON_VAL_IDS = text_ids_full[COMMON_VAL_START:COMMON_VAL_END]
COMMON_VAL_STARTS = np.arange(max(len(COMMON_VAL_IDS) - SEQ_LEN, 0), dtype=np.int64)

# RARE 풀 = 200M reference 기준 단일 고정(트랙 무관). vocab을 잡은 것과 동일 슬라이스라
# 앵커로 일관. 5M 공통 val 겹침은 rare 임계(<5회) 판정에 사실상 영향 없음.
_ref_ids = text_ids_full[:min(VOCAB_CHARS, len(text_ids_full))]
RARE_TOKEN_IDS, TRAIN_TOKEN_FREQ, RARE_TOKEN_MODE = build_rare_token_pool(_ref_ids, idx2char)
del _ref_ids
print(
    f"[COMMON-VAL] range=[{COMMON_VAL_START:,}, {COMMON_VAL_END:,}) "
    f"chars={len(COMMON_VAL_IDS):,} windows={len(COMMON_VAL_STARTS):,} | "
    f"rare_pool={RARE_TOKEN_IDS.size} (200M-ref, fixed all tracks)"
)


def activate_data_track(track_name, corpus_chars):
    """Activate one EP1 data-scaling track.

    v43(-fix) keeps vocab/model/eval fixed and changes only how much prefix data
    is used. val = COMMON_VAL_IDS (전 트랙 동일). train = 이 prefix에서 공통 val
    윈도우를 건드리는 시작점만 제외. RARE 풀은 전역 고정(재계산 X). TRAIN_STRIDE 고정.
    """
    global train_ids, val_ids, train_starts, val_starts
    global ACTIVE_TRACK_INFO, n_batches, total_steps

    available_chars = min(int(corpus_chars), len(text_ids_full))
    assert available_chars >= COMMON_VAL_END, (
        f"track {track_name}: available={available_chars:,} < common val end "
        f"{COMMON_VAL_END:,} — 공통 val 구간을 담을 수 없음"
    )
    ids = text_ids_full[:available_chars]

    # val = 전 트랙 공통 holdout. train_ids는 prefix 전체를 그대로 참조하되,
    # 아래 mask로 공통 val 윈도우를 학습에서 제외(누수 차단).
    train_ids = ids
    val_ids = COMMON_VAL_IDS
    val_starts = COMMON_VAL_STARTS

    all_starts = np.arange(0, len(train_ids) - SEQ_LEN, TRAIN_STRIDE, dtype=np.int64)
    # 윈도우 [s, s+SEQ_LEN] (+1 target 포함)가 [COMMON_VAL_START, COMMON_VAL_END)와
    # 겹치면 제외. keep = 완전히 val 앞 OR 완전히 val 뒤.
    keep = (all_starts + SEQ_LEN + 1 <= COMMON_VAL_START) | (all_starts >= COMMON_VAL_END)
    train_starts = all_starts[keep]

    n_batches = math.ceil(len(train_starts) / BATCH_SIZE)
    total_steps = n_batches * EPOCHS
    unk_count = int((ids == 0).sum())
    unk_rate = float(unk_count / max(len(ids), 1))
    train_chars_eff = int(available_chars - (COMMON_VAL_END - COMMON_VAL_START))
    ACTIVE_TRACK_INFO = {
        'track': track_name,
        'requested_chars': int(corpus_chars),
        'actual_chars': int(available_chars),
        'train_chars': train_chars_eff,          # prefix - 공통 val holdout (근사)
        'val_chars': int(len(val_ids)),
        'common_val_range': [COMMON_VAL_START, COMMON_VAL_END],
        'train_windows': int(len(train_starts)),
        'val_windows': int(len(val_starts)),
        'train_stride': int(TRAIN_STRIDE),
        'epochs': int(EPOCHS),
        'total_steps': int(total_steps),
        'unk_count': unk_count,
        'unk_rate': unk_rate,
        'rare_token_mode': RARE_TOKEN_MODE,
    }
    print(
        f"[DATA-{track_name}] chars={available_chars:,} | "
        f"train~{train_chars_eff:,} val={len(val_ids):,}(shared) | "
        f"starts={len(train_starts):,}/{len(val_starts):,} | "
        f"batches={n_batches:,} | unk={unk_count:,} ({unk_rate:.6%})"
    )
    return ACTIVE_TRACK_INFO


def pack_batch(starts, ids_array):
    seq_len = SEQ_LEN + 1
    offsets = np.arange(seq_len, dtype=np.int64)
    idx = starts[:, None] + offsets[None, :]
    sequences = ids_array[idx]
    x = torch.tensor(sequences[:, :-1], device=DEVICE, dtype=torch.long)
    y = torch.tensor(sequences[:, 1:],  device=DEVICE, dtype=torch.long)
    return x, y


# ============================================================
# [SECTION 8] 장르별 생성 (LIF 제거 버전)
# ============================================================
def _sample_next_char(next_logits, temperature, top_k):
    unk_id = char2idx.get('<UNK>', 0)
    next_logits = next_logits.float().clone()
    if 0 <= unk_id < next_logits.numel():
        next_logits[unk_id] = -1e9
    if temperature <= 0:
        chosen = torch.argmax(next_logits).item()
    else:
        next_logits = next_logits / temperature
        k = min(top_k, next_logits.numel())
        vals, top_ids = torch.topk(next_logits, k)
        probs = torch.softmax(vals, dim=-1)
        chosen = top_ids[torch.multinomial(probs, 1)].item()
    next_char = idx2char.get(chosen, ' ')
    if next_char == '<UNK>':
        next_char = ' '
    return chosen, next_char


def _format_state_norms(rwkv_states):
    prev_norms, a_norms, b_norms = [], [], []
    for state in rwkv_states or []:
        if state is None:
            continue
        prev_x, a, b = state
        prev_norms.append(prev_x.float().norm(dim=-1).mean())
        a_norms.append(a.float().norm(dim=-1).mean())
        b_norms.append(b.float().norm(dim=-1).mean())

    def _avg(values):
        if not values:
            return 0.0
        return torch.stack(values).mean().item()

    return _avg(prev_norms), _avg(a_norms), _avg(b_norms)


def _log_state_norms(step_idx, rwkv_states):
    prev_norm, a_norm, b_norm = _format_state_norms(rwkv_states)
    print(
        f"[STATE] step={step_idx:>3} | "
        f"prev_x={prev_norm:.3f} | a={a_norm:.3f} | b={b_norm:.3f}"
    )


def reset_rescale_stats(model_raw):
    """v38: 생성 시작 전 rescale hit 카운터 리셋 (전 레이어 tm 버퍼)."""
    for block in model_raw.blocks:
        block.tm.rescale_hits.zero_()
        block.tm.rescale_max_scale.fill_(1.0)


def report_rescale_stats(model_raw, label=""):
    """v38: 생성 후 rescale 집계. hits=0 = 폭주 무발생(STATE_NORM_MAX 미도달)."""
    total_hits = 0
    max_scale = 1.0
    for block in model_raw.blocks:
        total_hits += int(block.tm.rescale_hits.item())
        max_scale = max(max_scale, float(block.tm.rescale_max_scale.item()))
    print(f"[RESCALE]{label} hits={total_hits} max_scale={max_scale:.3e}")
    return total_hits, max_scale


@torch.no_grad()
def generate_text(
    prompt,
    target_model=None,
    max_new=GEN_MAX_NEW_TOKENS,
    temperature=GEN_TEMPERATURE,
    top_k=GEN_TOP_K,
    use_state_passing=STATE_PASSING_GEN,
    log_state_norms=GEN_LOG_STATE_NORMS,
):
    if target_model is None:
        raise ValueError("generate_text requires target_model; global model fallback is disabled.")
    model_raw = target_model._orig_mod if hasattr(target_model, '_orig_mod') else target_model
    model_raw.eval()
    text_gen = list(prompt)

    if not use_state_passing:
        for _ in range(max_new):
            context = text_gen[-SEQ_LEN:]
            ids = [char2idx.get(c, 0) for c in context]
            ids_t = torch.tensor([ids], device=DEVICE)
            with autocast_ctx():
                logits = model_raw(ids_t)
            chosen, next_char = _sample_next_char(logits[0, -1], temperature, top_k)
            text_gen.append(next_char)
        return ''.join(text_gen)

    if GEN_LOG_RESCALE:
        reset_rescale_stats(model_raw)
    prompt_ids = [char2idx.get(c, 0) for c in text_gen]
    rwkv_states = None
    next_logits = None

    for token_id in prompt_ids:
        ids_t = torch.tensor([[token_id]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            next_logits, rwkv_states = model_raw.step_token(ids_t, rwkv_states)

    if next_logits is None:
        seed_id = char2idx.get(' ', 0)
        ids_t = torch.tensor([[seed_id]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            next_logits, rwkv_states = model_raw.step_token(ids_t, rwkv_states)
        text_gen = [' ']

    if log_state_norms:
        _log_state_norms(0, rwkv_states)

    log_steps = set(STATE_NORM_LOG_STEPS)
    for step_idx in range(1, max_new + 1):
        chosen, next_char = _sample_next_char(next_logits[0], temperature, top_k)
        text_gen.append(next_char)

        ids_t = torch.tensor([[chosen]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            next_logits, rwkv_states = model_raw.step_token(ids_t, rwkv_states)

        if log_state_norms and step_idx in log_steps:
            _log_state_norms(step_idx, rwkv_states)

    if GEN_LOG_RESCALE:
        report_rescale_stats(model_raw, label=f" '{prompt[:12]}'")
    return ''.join(text_gen)


def run_generation_suite(ep_num, target_model=None, label=""):
    print(f"\n{'='*60}")
    mode = "state-passing" if STATE_PASSING_GEN else "stateless"
    print(f"[GEN-{label}] EP {ep_num} — 장르별 생성 ({mode})")
    print(f"{'='*60}")
    samples = {}
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] {prompt}")
        print("-" * 40)
        text = generate_text(
            prompt,
            target_model=target_model,
            use_state_passing=STATE_PASSING_GEN,
            log_state_norms=GEN_LOG_STATE_NORMS and i <= STATE_NORM_LOG_PROMPT_LIMIT,
        )
        print(text)
        samples[prompt] = text
    print(f"\n[GEN-{label}] EP {ep_num} 완료!")
    return samples


# ============================================================
# [SECTION 8b] Native 메트릭 — 글림 substrate 효과 직접 측정
# ============================================================
@torch.no_grad()
def measure_gahwoek_cosine(model, char2idx):
    """가획 close cosine과 random far cosine의 gap을 함께 측정한다.

    가획 관계 초성쌍 4개: (ㄱ,ㅋ), (ㄷ,ㅌ), (ㅂ,ㅍ), (ㅈ,ㅊ)
    받침 없는 21 모음 모두 결합 → 4 × 21 = 84 음절쌍
    각 쌍에 대해 model.glim_emb([id1])과 model.glim_emb([id2])의 cosine
    평균 cosine을 계산한다.

    close cosine만 보면 전체 임베딩 collapse와 구분이 안 되므로,
    같은 개수의 random far pair cosine을 같이 뽑고 gap(close-far)을 반환한다.
    """
    model_raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    model_raw.eval()

    def _pair_cosines(id_pairs):
        if not id_pairs:
            return []
        ids_np = np.array(id_pairs, dtype=np.int64)
        ids_t = torch.tensor(ids_np, device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            emb = model_raw.glim_emb(ids_t)  # (N, 2, HIDDEN)
        v_a = emb[:, 0, :].float()
        v_b = emb[:, 1, :].float()
        return F.cosine_similarity(v_a, v_b, dim=-1).detach().cpu().tolist()

    pairs = [('ㄱ', 'ㅋ'), ('ㄷ', 'ㅌ'), ('ㅂ', 'ㅍ'), ('ㅈ', 'ㅊ')]
    close_pairs = []

    for cho_a, cho_b in pairs:
        cho_a_idx = CHOSUNG_LIST.index(cho_a)
        cho_b_idx = CHOSUNG_LIST.index(cho_b)
        for jung_idx in range(len(JUNGSUNG_LIST)):
            # 받침 없음 (jong_i=0)
            code_a = 0xAC00 + cho_a_idx * 21 * 28 + jung_idx * 28
            code_b = 0xAC00 + cho_b_idx * 21 * 28 + jung_idx * 28
            char_a = chr(code_a)
            char_b = chr(code_b)
            if char_a not in char2idx or char_b not in char2idx:
                continue
            id_a = char2idx[char_a]
            id_b = char2idx[char_b]
            close_pairs.append((id_a, id_b))

    close_cosines = _pair_cosines(close_pairs)
    if not close_cosines:
        print("[GAHWOEK] 측정 실패 (가획쌍 음절이 vocab에 없음).")
        return float("nan"), float("nan"), float("nan")

    hangul_ids = np.array(
        [tid for ch, tid in char2idx.items() if is_hangul_syllable(ch)],
        dtype=np.int64,
    )
    rng = np.random.default_rng(NATIVE_PAIR_RNG_SEED)
    far_pairs = []
    attempts = 0
    max_attempts = max(100, len(close_pairs) * 50)
    close_pair_set = {tuple(pair) for pair in close_pairs}
    close_pair_set.update((b, a) for a, b in close_pairs)
    while len(far_pairs) < len(close_pairs) and hangul_ids.size >= 2 and attempts < max_attempts:
        a, b = rng.choice(hangul_ids, size=2, replace=False)
        pair = (int(a), int(b))
        if pair not in close_pair_set:
            far_pairs.append(pair)
        attempts += 1

    far_cosines = _pair_cosines(far_pairs)
    close_avg = float(np.mean(close_cosines))
    far_avg = float(np.mean(far_cosines)) if far_cosines else float("nan")
    gap = close_avg - far_avg if far_cosines else float("nan")
    print(
        f"[GAHWOEK] close_n={len(close_cosines)} close={close_avg:.4f} | "
        f"far_n={len(far_cosines)} far={far_avg:.4f} | gap={gap:.4f}"
    )
    return close_avg, far_avg, gap


@torch.no_grad()
def measure_rare_token_entropy(model, rare_token_ids, rare_token_mode):
    """전역에서 계산한 train 기준 rare/bottom-frequency pool로 entropy를 측정한다.

    Counter(text_ids.tolist()) 같은 50M Python list 변환을 피하고,
    후보 없음이 0점으로 기록되는 오류를 막는다.
    """
    model_raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    model_raw.eval()

    if rare_token_ids is None or len(rare_token_ids) == 0:
        print("[RARE] 측정 후보 없음. entropy=nan")
        return float("nan")

    rng = np.random.default_rng(RARE_TOKEN_RNG_SEED)
    rare_token_ids = np.asarray(rare_token_ids, dtype=np.int64)
    sample_n = min(RARE_TOKEN_SAMPLE_SIZE, len(rare_token_ids))
    sampled = rng.choice(rare_token_ids, size=sample_n, replace=False)

    # 각 rare token에 대해 [PAD, rare] 입력 → 다음 logit entropy
    pad_id = char2idx.get('<UNK>', 0)
    entropies = []
    for tid in sampled:
        seq = torch.tensor([[pad_id, int(tid)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            logits = model_raw(seq)  # (1, 2, V)
        last_logits = logits[0, -1].float()  # (V,)
        probs = F.softmax(last_logits, dim=-1)
        # 안정적인 entropy: -sum(p * log(p+eps))
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
        entropies.append(ent)

    avg = float(np.mean(entropies))
    print(f"[RARE] mode={rare_token_mode} n={len(entropies)} "
          f"평균 entropy = {avg:.4f} (낮을수록 자신감)")
    return avg


@torch.no_grad()
def measure_distance_predictability(model, n_batches=DIST_PRED_BATCHES):
    """거리별 예측력 — 윈도우 앞/중간/뒤 구간별 per-token CE (v34 신규).

    뒤 구간일수록 쓸 수 있는 과거 문맥이 길다. decay가 병목이면 문맥이 늘어도
    뒤 구간 CE가 충분히 안 내려간다. 고정 시드 → 전 트랙이 같은 시퀀스로 측정.
    구간은 SEQ_LEN//3 자동 (256창: front=[0:85] mid=[85:170] back=[170:256]).
    (위치 0은 문맥 1토큰 — 전 트랙 동일 조건이라 비교에 영향 없음.)
    """
    model_raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    model_raw.eval()
    rng = np.random.default_rng(DIST_PRED_RNG_SEED)
    per_pos_ce = torch.zeros(SEQ_LEN, dtype=torch.float64)
    n_seen = 0
    for _ in range(n_batches):
        sel = rng.choice(len(val_starts), size=min(BATCH_SIZE, len(val_starts)), replace=False)
        vx, vy = pack_batch(val_starts[sel], val_ids)
        with autocast_ctx():
            logits = model_raw(vx)
        ce = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            vy.reshape(-1),
            reduction='none',
        ).reshape(vy.shape)              # (B, T)
        per_pos_ce += ce.double().mean(dim=0).cpu()
        n_seen += 1
    per_pos_ce /= max(1, n_seen)
    third = SEQ_LEN // 3
    front = per_pos_ce[:third].mean().item()
    mid = per_pos_ce[third:2 * third].mean().item()
    back = per_pos_ce[2 * third:].mean().item()
    print(f"[DIST-PRED] front={front:.4f} | mid={mid:.4f} | back={back:.4f} | "
          f"back-front={back - front:+.4f} (음수 클수록 먼 문맥 활용)")
    return front, mid, back


# ============================================================
# [SECTION 9] GLIM 본체 학습 (v34: 4트랙 ablation)
# ============================================================
SAVE_DIR = '/content/drive/MyDrive/'
# v43-fix(2026-07-05): 캐시 키 버전 태그 'glim43b_'. 메인 루프가 os.path.exists면
# 학습을 스킵하고 옛 ckpt 결과를 그대로 주워오는데, 드라이브에 구버전(트랙별 val로
# 잰) glim43_*.pt가 하나라도 있으면 새 공통-val 커브에 옛 잣대 점이 조용히 섞인다.
# 파일명을 갈라서 옛 ckpt가 자동 무시되게 함(드라이브 수동 청소 의존 X).
RESULTS_PATH = SAVE_DIR + 'glim2_05_results.json'
# 체크포인트: glim2_05_{jamo_indep,jamo_chain}.pt
def _ckpt_path(track):
    return SAVE_DIR + f'glim2_05_{track}.pt'

def reset_runtime_rng(seed, label):
    """모델 초기화/검증/생성 사이에서 난수 상태가 새지 않도록 명시적으로 재고정."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[RNG] {label}: seed={seed}")


# ── RWKV_HEAD_TEMPLATE 복구 (v31 init 순서 재현, 3트랙 공정 비교용) ──
# v31 init 순서 재현 → RWKV+head 초기 템플릿 생성 (학습 전 가중치)
# 3트랙 공정 비교 위해 같은 RWKV+head로 시작.
# warm-start 절대 X (v31/v32 학습 완료 ckpt 로드 X).
# v31 GLIM31Model init 순서: GLIMStructEmbedding(full71, depth=2) → snntorch.Leaky → RWKV blocks → head
print(f"\n[TEMPLATE] v31 init 순서 재현 → RWKV+head 초기 템플릿 생성 (학습 전 가중치)...")
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# v31 GLIMStructEmbedding(71d, depth=2) RNG 흉내 (Linear 2개만 RNG 먹음)
_dummy_v31_mlp = nn.Sequential(
    nn.Linear(71, 256),
    nn.GELU(),
    nn.Dropout(DROPOUT),
    nn.Linear(256, HIDDEN),
    nn.LayerNorm(HIDDEN),
    nn.Dropout(DROPOUT),
).to(DEVICE)
# 이 시점 RNG = v31 RWKVBlock init 직전

_template_blocks = nn.ModuleList(
    [RWKVBlock(HIDDEN) for _ in range(N_LAYERS)]
).to(DEVICE)
_template_head = nn.Linear(HIDDEN, VOCAB_SIZE).to(DEVICE)

RWKV_HEAD_TEMPLATE = {}
for k, v in _template_blocks.state_dict().items():
    RWKV_HEAD_TEMPLATE[f'blocks.{k}'] = v.detach().cpu().clone()
for k, v in _template_head.state_dict().items():
    RWKV_HEAD_TEMPLATE[f'head.{k}'] = v.detach().cpu().clone()

print(f"[TEMPLATE] Captured {len(RWKV_HEAD_TEMPLATE)} RWKV+head 초기 가중치 (3트랙 공정 비교용).")
del _dummy_v31_mlp, _template_blocks, _template_head
if torch.cuda.is_available():
    torch.cuda.empty_cache()


def make_lr_lambda():
    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return step / max(1, WARMUP_STEPS)
        progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return lr_lambda


# ── RWKV 수치 검증 함수 (chunked scan ↔ naive, step ↔ forward) ──
def _verify_rwkv_chunked_scan(model_to_check):
    print("[VERIFY] RWKV chunked scan vs naive per-t loop...")
    tm = model_to_check.blocks[0].tm
    tm.eval()
    torch.manual_seed(0)
    x_test = torch.randn(2, 32, HIDDEN, device=DEVICE, dtype=torch.float32)
    with torch.no_grad():
        y_chunked = tm(x_test)
        y_naive = tm._naive_forward(x_test)
    diff = (y_chunked - y_naive).abs()
    max_err = diff.max().item()
    mean_err = diff.mean().item()
    print(f"[VERIFY] max_err={max_err:.2e} | mean_err={mean_err:.2e}")
    assert max_err < 1e-3, (
        f"RWKV chunked scan mismatches naive loop (max_err={max_err:.2e}). "
        "Silent bug — abort training."
    )
    print("[VERIFY] PASS — chunked scan numerically equivalent to naive loop.")
    tm.train()


def _verify_rwkv_step(model_to_check):
    print("[VERIFY] RWKV step (recurrent) vs forward (parallel)...")
    tm = model_to_check.blocks[0].tm
    tm.eval()
    torch.manual_seed(0)
    T_test = 32
    x_test = torch.randn(2, T_test, HIDDEN, device=DEVICE, dtype=torch.float32)
    with torch.no_grad():
        y_full = tm(x_test)  # (B, T, D)
        state = None
        y_step = torch.zeros_like(y_full)
        for t in range(T_test):
            y_t, state = tm.step(x_test[:, t, :], state)
            y_step[:, t, :] = y_t
    diff = (y_full - y_step).abs()
    max_err = diff.max().item()
    mean_err = diff.mean().item()
    print(f"[VERIFY] max_err={max_err:.2e} | mean_err={mean_err:.2e}")
    assert max_err < 1e-3, (
        f"RWKV step mismatches forward (max_err={max_err:.2e}). "
        "State-passing generation will diverge from training — abort."
    )
    print("[VERIFY] PASS — step recurrent equivalent to forward parallel.")
    tm.train()


# ============================================================
# [SECTION J] 자모 테이블 / 모델 / 손실 / 평가 / 생성
# ============================================================
# ── 자모 인덱스 테이블 (vocab 기준, DEVICE 상주) ──
NH_LIST = ['<UNK>'] + [c for c in chars if not is_hangul_syllable(c)]
N_NH = len(NH_LIST)
_nh_pos = {c: k for k, c in enumerate(NH_LIST)}

_is_h = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
_cho_i = torch.zeros(VOCAB_SIZE, dtype=torch.long)
_jung_i = torch.zeros(VOCAB_SIZE, dtype=torch.long)
_jong_i = torch.zeros(VOCAB_SIZE, dtype=torch.long)
_nh_i = torch.zeros(VOCAB_SIZE, dtype=torch.long)
for _cid in range(VOCAB_SIZE):
    _ch = idx2char.get(_cid, '')
    if is_hangul_syllable(_ch):
        _si = ord(_ch) - 0xAC00
        _is_h[_cid] = True
        _cho_i[_cid] = _si // (21 * 28)
        _jung_i[_cid] = (_si % (21 * 28)) // 28
        _jong_i[_cid] = _si % 28
    else:
        _nh_i[_cid] = _nh_pos.get(_ch, 0)
IS_H = _is_h.to(DEVICE)
CHO_IDX = _cho_i.to(DEVICE)
JUNG_IDX = _jung_i.to(DEVICE)
JONG_IDX = _jong_i.to(DEVICE)
NH_IDX = _nh_i.to(DEVICE)
print(f"[JAMO-TABLE] hangul={int(IS_H.sum())}/{VOCAB_SIZE} | nonhangul list={N_NH} (UNK 포함)")


class GLIM5Model(nn.Module):
    """본체(58비트+MLP1+RWKV6L, float) + 자모 분해 출력 head.

    mode='indep': p(초|h)·p(중|h)·p(종|h)
    mode='chain': p(초|h)·p(중|h,초)·p(종|h,초,중) — 교사강요 학습, 조건 임베딩 E_JAMO
    공통: type gate(한글/비한글) + 비한글 소형 head. 전 head 학습층 (고정 기하 없음).
    """
    def __init__(self, struct_table, depth, mode):
        super().__init__()
        assert mode in ('indep', 'chain')
        self.mode = mode
        self.glim_emb = GLIMStructEmbedding(struct_table, depth=depth)
        self.blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])
        self.type_head = nn.Linear(HIDDEN, 2)
        self.nh_head = nn.Linear(HIDDEN, N_NH)
        self.cho_head = nn.Linear(HIDDEN, 19)
        if mode == 'chain':
            self.cho_emb = nn.Embedding(19, E_JAMO)
            self.jung_emb = nn.Embedding(21, E_JAMO)
            self.jung_head = nn.Linear(HIDDEN + E_JAMO, 21)
            self.jong_head = nn.Linear(HIDDEN + 2 * E_JAMO, 28)
        else:
            self.jung_head = nn.Linear(HIDDEN, 21)
            self.jong_head = nn.Linear(HIDDEN, 28)

    def core(self, char_ids):
        h = self.glim_emb(char_ids)
        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, char_ids):
        # torch.compile 대상 = core 그래프 (head/loss는 fp32 eager)
        return self.core(char_ids)

    def jung_in(self, h, cho_t):
        if self.mode == 'chain':
            return torch.cat([h, self.cho_emb(cho_t)], dim=-1)
        return h

    def jong_in(self, h, cho_t, jung_t):
        if self.mode == 'chain':
            return torch.cat([h, self.cho_emb(cho_t), self.jung_emb(jung_t)], dim=-1)
        return h

    def step_core(self, char_ids, rwkv_states=None):
        x_t = self.glim_emb(char_ids).squeeze(1)
        if rwkv_states is None:
            rwkv_states = [None] * len(self.blocks)
        new_states = []
        for block, st in zip(self.blocks, rwkv_states):
            x_t, ns = block.step(x_t, st)
            new_states.append(ns)
        return x_t, new_states


def jamo_full_nll(model, h, y, smoothing=0.0):
    """전체 사건공간 정규화 NLL (B,T). base vocab CE와 직접 비교 가능."""
    B, T, _ = h.shape
    hf = h.reshape(B * T, -1)
    yf = y.reshape(B * T)
    is_h = IS_H[yf]
    ce = lambda lg, tg: F.cross_entropy(lg, tg, reduction='none',
                                        label_smoothing=smoothing)
    nll = ce(model.type_head(hf), is_h.long())
    cho_t, jung_t, jong_t = CHO_IDX[yf], JUNG_IDX[yf], JONG_IDX[yf]
    nll_h = (ce(model.cho_head(hf), cho_t)
             + ce(model.jung_head(model.jung_in(hf, cho_t)), jung_t)
             + ce(model.jong_head(model.jong_in(hf, cho_t, jung_t)), jong_t))
    nll_nh = ce(model.nh_head(hf), NH_IDX[yf])
    nll = nll + torch.where(is_h, nll_h, nll_nh)
    return nll.reshape(B, T)


@torch.no_grad()
def jamo_accs(model, n_batches=8):
    """교사강요 per-head acc + 탐욕 연쇄 음절 acc (+type/nh acc)."""
    model.eval()
    rng = np.random.default_rng(SEED + 7000)
    tot = {k: 0 for k in ['h_pos', 'cho', 'jung', 'jong', 'syl', 'type_ok',
                          'nh_pos', 'nh_ok', 'all_pos']}
    for _ in range(n_batches):
        sel = rng.choice(len(val_starts), size=min(BATCH_SIZE, len(val_starts)), replace=False)
        vx, vy = pack_batch(val_starts[sel], val_ids)
        with autocast_ctx():
            h = model.core(vx)
        hf = h.reshape(-1, h.shape[-1]).float()
        yf = vy.reshape(-1)
        is_h = IS_H[yf]
        type_pred = model.type_head(hf).argmax(-1).bool()
        tot['type_ok'] += int((type_pred == is_h).sum())
        tot['all_pos'] += int(yf.numel())
        # 교사강요 acc
        cho_t, jung_t, jong_t = CHO_IDX[yf], JUNG_IDX[yf], JONG_IDX[yf]
        cho_p = model.cho_head(hf).argmax(-1)
        jung_p_tf = model.jung_head(model.jung_in(hf, cho_t)).argmax(-1)
        jong_p_tf = model.jong_head(model.jong_in(hf, cho_t, jung_t)).argmax(-1)
        tot['cho'] += int(((cho_p == cho_t) & is_h).sum())
        tot['jung'] += int(((jung_p_tf == jung_t) & is_h).sum())
        tot['jong'] += int(((jong_p_tf == jong_t) & is_h).sum())
        tot['h_pos'] += int(is_h.sum())
        # 탐욕 연쇄 음절 acc (생성과 동일 경로)
        jung_g = model.jung_head(model.jung_in(hf, cho_p)).argmax(-1)
        jong_g = model.jong_head(model.jong_in(hf, cho_p, jung_g)).argmax(-1)
        syl_ok = (cho_p == cho_t) & (jung_g == jung_t) & (jong_g == jong_t) & is_h
        tot['syl'] += int(syl_ok.sum())
        # 비한글
        nh_mask = ~is_h
        nh_p = model.nh_head(hf).argmax(-1)
        tot['nh_ok'] += int(((nh_p == NH_IDX[yf]) & nh_mask).sum())
        tot['nh_pos'] += int(nh_mask.sum())
    hp = max(tot['h_pos'], 1)
    res = {'cho_acc': tot['cho'] / hp, 'jung_acc': tot['jung'] / hp,
           'jong_acc': tot['jong'] / hp, 'syl_acc': tot['syl'] / hp,
           'type_acc': tot['type_ok'] / max(tot['all_pos'], 1),
           'nh_acc': tot['nh_ok'] / max(tot['nh_pos'], 1)}
    print(f"[ACC] cho={res['cho_acc']:.4f} jung={res['jung_acc']:.4f} "
          f"jong={res['jong_acc']:.4f} | syl(greedy)={res['syl_acc']:.4f} | "
          f"type={res['type_acc']:.4f} nh={res['nh_acc']:.4f}")
    return res


@torch.no_grad()
def measure_dist_pred_jamo(model, n_batches=DIST_PRED_BATCHES):
    """거리별 예측력 — 전공간 NLL 기준 (base의 CE와 동일 단위/시드)."""
    model.eval()
    rng = np.random.default_rng(DIST_PRED_RNG_SEED)
    per_pos = torch.zeros(SEQ_LEN, dtype=torch.float64)
    n_seen = 0
    for _ in range(n_batches):
        sel = rng.choice(len(val_starts), size=min(BATCH_SIZE, len(val_starts)), replace=False)
        vx, vy = pack_batch(val_starts[sel], val_ids)
        with autocast_ctx():
            h = model.core(vx)
        nll = jamo_full_nll(model, h.float(), vy)
        per_pos += nll.double().mean(dim=0).cpu()
        n_seen += 1
    per_pos /= max(1, n_seen)
    third = SEQ_LEN // 3
    f_, m_, b_ = (per_pos[:third].mean().item(), per_pos[third:2*third].mean().item(),
                  per_pos[2*third:].mean().item())
    print(f"[DIST-PRED] front={f_:.4f} | mid={m_:.4f} | back={b_:.4f} | Δ={b_-f_:+.4f}")
    return f_, m_, b_


@torch.no_grad()
def measure_rare_entropy_jamo(model, rare_ids, mode_label):
    """전체 조립 분포(비한글+11,172 음절)의 엔트로피 — 열거로 정확 계산.

    ★ support가 base(vocab 2.5k)와 다르므로 base와 비교 금지. jamo 트랙 간 전용."""
    model.eval()
    if rare_ids is None or len(rare_ids) == 0:
        return float('nan')
    rng = np.random.default_rng(RARE_TOKEN_RNG_SEED)
    sampled = rng.choice(np.asarray(rare_ids, dtype=np.int64),
                         size=min(RARE_TOKEN_SAMPLE_SIZE, len(rare_ids)), replace=False)
    pad_id = char2idx.get('<UNK>', 0)
    ents = []
    all_cho = torch.arange(19, device=DEVICE)
    all_jung = torch.arange(21, device=DEVICE)
    for tid in sampled:
        seq = torch.tensor([[pad_id, int(tid)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            h = model.core(seq)[0, -1].float()
        lp_type = F.log_softmax(model.type_head(h), dim=-1)          # (2,)
        lp_nh = F.log_softmax(model.nh_head(h), dim=-1) + lp_type[0]  # (N_NH,)
        lp_cho = F.log_softmax(model.cho_head(h), dim=-1)             # (19,)
        h19 = h.unsqueeze(0).expand(19, -1)
        lp_jung = F.log_softmax(model.jung_head(model.jung_in(h19, all_cho)), dim=-1)  # (19,21)
        h399 = h.unsqueeze(0).expand(19 * 21, -1)
        cho399 = all_cho.repeat_interleave(21)
        jung399 = all_jung.repeat(19)
        lp_jong = F.log_softmax(model.jong_head(model.jong_in(h399, cho399, jung399)), dim=-1)  # (399,28)
        joint = (lp_cho[:, None, None] + lp_jung[:, :, None]
                 + lp_jong.reshape(19, 21, 28)) + lp_type[1]          # (19,21,28)
        lp_all = torch.cat([lp_nh, joint.reshape(-1)])
        p = lp_all.exp()
        ents.append(float(-(p * lp_all).sum()))
    avg = float(np.mean(ents))
    print(f"[RARE-JAMO] mode={mode_label} n={len(ents)} entropy={avg:.4f} "
          f"(support 확대 — base와 비교 금지)")
    return avg


@torch.no_grad()
def generate_text_jamo(prompt, model, max_new=GEN_MAX_NEW_TOKENS,
                       temperature=GEN_TEMPERATURE):
    """자모 조립 샘플러. OOV 음절 방출 허용(카운트), 다음 입력은 UNK 대체."""
    model.eval()
    text_gen = list(prompt)
    oov, total_h = 0, 0
    states = None
    h_t = None
    for c in text_gen:
        ids_t = torch.tensor([[char2idx.get(c, 0)]], device=DEVICE)
        with autocast_ctx():
            h_t, states = model.step_core(ids_t, states)
    def _samp(logits):
        p = torch.softmax(logits.float() / max(temperature, 1e-6), dim=-1)
        return int(torch.multinomial(p, 1))
    for _ in range(max_new):
        hf = h_t.float()
        t_ = _samp(model.type_head(hf)[0:1].squeeze(0))
        if t_ == 0:
            lg = model.nh_head(hf).squeeze(0).clone()
            lg[0] = -1e9                       # UNK 방출 금지
            ch = NH_LIST[_samp(lg)]
        else:
            cho = _samp(model.cho_head(hf).squeeze(0))
            cho_t = torch.tensor([cho], device=DEVICE)
            jung = _samp(model.jung_head(model.jung_in(hf, cho_t)).squeeze(0))
            jung_t = torch.tensor([jung], device=DEVICE)
            jong = _samp(model.jong_head(model.jong_in(hf, cho_t, jung_t)).squeeze(0))
            ch = chr(0xAC00 + cho * 588 + jung * 28 + jong)
            total_h += 1
            if ch not in char2idx:
                oov += 1
        text_gen.append(ch)
        nid = char2idx.get(ch, 0)
        ids_t = torch.tensor([[nid]], device=DEVICE)
        with autocast_ctx():
            h_t, states = model.step_core(ids_t, states)
    return ''.join(text_gen), oov, total_h


def run_gen_suite_jamo(model, label=""):
    print(f"\n{'='*60}\n[GEN-{label}] 장르별 생성 (자모 조립 샘플러)\n{'='*60}")
    samples, oov_sum, h_sum = {}, 0, 0
    for k, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{k}] {prompt}\n" + "-" * 40)
        text, oov, th = generate_text_jamo(prompt, model)
        print(text)
        samples[prompt] = text
        oov_sum += oov
        h_sum += th
    rate = oov_sum / max(h_sum, 1)
    print(f"\n[OOV] 방출 {oov_sum}/{h_sum} 한글음절 = {rate:.4%} "
          f"({'건강' if rate < OOV_HEALTH_LINE else '불안정 — EP1 기준 초과'})")
    return samples, rate


def run_experiment(track, mode, run_verify=False):
    """GLIM2-05 자모 head 트랙 (float body). 03/04와 동일 가드."""
    table = struct_table_nonhangul
    track_info = activate_data_track(track, DATA_CHARS_FIXED)
    print(f"\n\n{'#'*70}\n# EXPERIMENT: glim2_05/{track} (mode={mode}, "
          f"data={track_info['actual_chars']:,}, steps={total_steps:,})\n{'#'*70}")

    reset_runtime_rng(SEED, f"glim2_05/{track}/model-init")
    raw_model = GLIM5Model(table, depth=MLP_DEPTH, mode=mode).to(DEVICE)

    current_state = raw_model.state_dict()
    overwritten = 0
    for k, v_cpu in RWKV_HEAD_TEMPLATE.items():
        if k in current_state:
            current_state[k] = v_cpu.to(DEVICE)
            overwritten += 1
    raw_model.load_state_dict(current_state)
    print(f"[TEMPLATE-APPLY] {overwritten} tensors (RWKV 공통 — head는 트랙 고유 init).")

    apply_decay_spread(raw_model, hl_max=DECAY_HL_MAX, power=DECAY_HL_POWER)
    report_decay_stats(model_blocks_w(raw_model), f"{track}/init")
    init_decay = decay_summary(model_blocks_w(raw_model))

    if run_verify:
        _verify_rwkv_chunked_scan(raw_model)
        _verify_rwkv_step(raw_model)

    head_params = sum(p.numel() for n, p in raw_model.named_parameters()
                      if not (n.startswith('glim_emb') or n.startswith('blocks')))
    total_params = sum(p.numel() for p in raw_model.parameters())

    reset_runtime_rng(TRACK_TRAIN_SEED, f"glim2_05/{track}/train")
    train_model = torch.compile(raw_model) if (USE_COMPILE and hasattr(torch, 'compile')) else raw_model
    opt = torch.optim.AdamW(train_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda())
    run_scaler = torch.amp.GradScaler('cuda', enabled=USE_SCALER) if USE_SCALER else None
    print(f"\n[START-glim2_05-{track}] Params: {total_params:,} "
          f"(head 계열: {head_params:,}) | Batches: {n_batches}")

    np.random.seed(TRACK_TRAIN_SEED)
    train_starts_local = train_starts.copy()
    np.random.shuffle(train_starts_local)

    raw_model.train()
    total_loss, total_raw, count = 0.0, 0.0, 0
    best_mini, bad_streak, diverged = float('inf'), 0, False

    for i in range(0, len(train_starts_local), BATCH_SIZE):
        x, y = pack_batch(train_starts_local[i:i + BATCH_SIZE], train_ids)
        with autocast_ctx():
            h = train_model(x)          # compiled core (bf16/fp16)
        # loss는 fp32 head 경로에서 eager (head가 소형이라 비용 무시 가능)
        loss = jamo_full_nll(raw_model, h.float(), y, smoothing=LABEL_SMOOTHING).mean()
        opt.zero_grad(set_to_none=True)
        if USE_SCALER:
            run_scaler.scale(loss).backward()
            run_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), MAX_GRAD_NORM)
            run_scaler.step(opt)
            run_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), MAX_GRAD_NORM)
            opt.step()
        scheduler.step()
        lv = loss.item()
        if not math.isfinite(lv):
            diverged = True
            print(f"[GUARD] non-finite loss (batch {i // BATCH_SIZE}) — 중단")
            break
        total_loss += lv
        with torch.no_grad():
            total_raw += jamo_full_nll(raw_model, h.detach().float(), y).mean().item()
        count += 1
        b = i // BATCH_SIZE
        if b % LOG_EVERY == 0:
            print(f"[glim2_05-{track}] B {b}/{n_batches} | NLL: {lv:.4f}")
        if b > 0 and b % MINI_VAL_EVERY == 0:
            raw_model.eval()
            mce, mc = 0.0, 0
            mi = np.random.choice(len(val_starts), min(MINI_VAL_SAMPLES, len(val_starts)), replace=False)
            with torch.no_grad():
                for j in range(0, len(mi), BATCH_SIZE):
                    vx, vy = pack_batch(val_starts[mi[j:j+BATCH_SIZE]], val_ids)
                    with autocast_ctx():
                        hh = raw_model.core(vx)
                    mce += jamo_full_nll(raw_model, hh.float(), vy).mean().item()
                    mc += 1
            avg_mini = mce / max(mc, 1)
            print(f"  [MiniVal-glim2_05-{track}] NLL: {avg_mini:.4f}")
            if not math.isfinite(avg_mini):
                diverged = True
                print("  [GUARD] non-finite minival — 중단")
                break
            if avg_mini > best_mini + DIVERGE_DELTA:
                bad_streak += 1
                print(f"  [GUARD] +{DIVERGE_DELTA} 초과 ({bad_streak}/{DIVERGE_PATIENCE})")
                if bad_streak >= DIVERGE_PATIENCE:
                    diverged = True
                    print(f"  [GUARD] {track} 발산 확정 — 중단")
                    break
            else:
                bad_streak = 0
            best_mini = min(best_mini, avg_mini)
            raw_model.train()

    raw_model.eval()
    vt, vc = 0.0, 0
    vs = np.random.choice(len(val_starts), min(50000, len(val_starts)), replace=False)
    with torch.no_grad():
        for j in range(0, len(vs), BATCH_SIZE):
            vx, vy = pack_batch(val_starts[vs[j:j+BATCH_SIZE]], val_ids)
            with autocast_ctx():
                hh = raw_model.core(vx)
            vt += jamo_full_nll(raw_model, hh.float(), vy).mean().item()
            vc += 1
    avg_val_ce = vt / max(vc, 1)
    val_ppl = math.exp(min(avg_val_ce, 20))
    val_bpc = avg_val_ce / math.log(2.0)
    print(f"\n[RESULT-glim2_05-{track}] raw {total_raw/max(count,1):.4f} | "
          f"Val NLL {avg_val_ce:.4f} | PPL {val_ppl:.2f} | BPC {val_bpc:.4f} | "
          f"diverged={diverged}")

    report_decay_stats(model_blocks_w(raw_model), f"{track}/learned")
    learned_decay = decay_summary(model_blocks_w(raw_model))

    accs = jamo_accs(raw_model)
    g_close, g_far, g_gap = measure_gahwoek_cosine(raw_model, char2idx)
    rare_e = measure_rare_entropy_jamo(raw_model, RARE_TOKEN_IDS, RARE_TOKEN_MODE)
    d_f, d_m, d_b = measure_dist_pred_jamo(raw_model)

    res = {'experiment_name': f'glim2_05_{track}', 'track': track, 'mode': mode,
           'diverged': diverged, 'params': total_params, 'head_params': head_params,
           'data_chars': track_info['actual_chars'], 'total_steps': int(total_steps),
           'train_ce_raw': total_raw / max(count, 1),
           'val_ce': avg_val_ce, 'val_ppl': val_ppl, 'bpc': val_bpc,
           'gahwoek_cos': g_close, 'gahwoek_far_cos': g_far, 'gahwoek_gap': g_gap,
           'rare_entropy_jamo': rare_e,
           'dist_front': d_f, 'dist_mid': d_m, 'dist_back': d_b,
           'init_decay': init_decay, 'learned_decay': learned_decay}
    res.update(accs)
    save = dict(res)
    save['model_state'] = raw_model.state_dict()
    torch.save(save, _ckpt_path(track))
    print(f"[SAVE-glim2_05-{track}] {_ckpt_path(track)}")

    if not diverged:
        reset_runtime_rng(TRACK_GEN_SEED, f"glim2_05/{track}/generation")
        samples, oov_rate = run_gen_suite_jamo(raw_model, label=f"glim2_05-{track}")
        res['samples'] = samples
        res['oov_rate'] = oov_rate
    else:
        res['samples'], res['oov_rate'] = {}, float('nan')
    return res


def _result_from_ckpt(track, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    print(f"[SKIP] {track}: {ckpt_path}")
    keys = ['experiment_name', 'track', 'mode', 'diverged', 'params', 'head_params',
            'data_chars', 'total_steps', 'train_ce_raw', 'val_ce', 'val_ppl', 'bpc',
            'cho_acc', 'jung_acc', 'jong_acc', 'syl_acc', 'type_acc', 'nh_acc',
            'gahwoek_cos', 'gahwoek_far_cos', 'gahwoek_gap', 'rare_entropy_jamo',
            'dist_front', 'dist_mid', 'dist_back', 'init_decay', 'learned_decay']
    out = {k: ckpt.get(k, float('nan')) for k in keys}
    out['samples'], out['oov_rate'] = {}, ckpt.get('oov_rate', float('nan'))
    return out


# ── base(float) 수입 + 음절 acc 평가 패스 (vocab argmax 분해 → 자모/음절 acc) ──
@torch.no_grad()
def eval_base_accs(base_state, n_batches=8):
    m = GLIM34Model(VOCAB_SIZE, struct_table_nonhangul, depth=MLP_DEPTH).to(DEVICE)
    cur = m.state_dict()
    for k, v in base_state.items():
        if k in cur:
            cur[k] = v.to(DEVICE)
    m.load_state_dict(cur)
    m.eval()
    rng = np.random.default_rng(SEED + 7000)
    tot = {k: 0 for k in ['h_pos', 'cho', 'jung', 'jong', 'syl', 'type_ok',
                          'nh_pos', 'nh_ok', 'all_pos']}
    for _ in range(n_batches):
        sel = rng.choice(len(val_starts), size=min(BATCH_SIZE, len(val_starts)), replace=False)
        vx, vy = pack_batch(val_starts[sel], val_ids)
        with autocast_ctx():
            logits = m(vx)
        pred = logits.argmax(-1).reshape(-1)
        yf = vy.reshape(-1)
        is_h = IS_H[yf]
        pred_h = IS_H[pred]
        tot['type_ok'] += int((pred_h == is_h).sum())
        tot['all_pos'] += int(yf.numel())
        tot['h_pos'] += int(is_h.sum())
        tot['cho'] += int(((CHO_IDX[pred] == CHO_IDX[yf]) & is_h & pred_h).sum())
        tot['jung'] += int(((JUNG_IDX[pred] == JUNG_IDX[yf]) & is_h & pred_h).sum())
        tot['jong'] += int(((JONG_IDX[pred] == JONG_IDX[yf]) & is_h & pred_h).sum())
        tot['syl'] += int(((pred == yf) & is_h).sum())
        nh_mask = ~is_h
        tot['nh_ok'] += int(((pred == yf) & nh_mask).sum())
        tot['nh_pos'] += int(nh_mask.sum())
    hp = max(tot['h_pos'], 1)
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {'cho_acc': tot['cho'] / hp, 'jung_acc': tot['jung'] / hp,
            'jong_acc': tot['jong'] / hp, 'syl_acc': tot['syl'] / hp,
            'type_acc': tot['type_ok'] / max(tot['all_pos'], 1),
            'nh_acc': tot['nh_ok'] / max(tot['nh_pos'], 1)}


# base 평가 패스 전에 데이터 활성화 필수 (val_starts 전역이 여기서 채워짐.
# 전 트랙 동일 50M이라 이후 run_experiment의 재활성화와 완전 동일 — 멱등)
activate_data_track("base_eval", DATA_CHARS_FIXED)

_bp = SAVE_DIR + BASE01_CKPT_NAME
assert os.path.exists(_bp), f"{_bp} 없음 — base 기준선 필수."
_bc = torch.load(_bp, map_location='cpu')
BASE_ROW = {'track': 'base(float)', 'mode': 'vocab', 'diverged': False,
            'params': _bc.get('params', 0), 'head_params': 1313793,
            'train_ce_raw': _bc.get('train_ce_raw', float('nan')),
            'val_ce': _bc.get('val_ce', float('nan')),
            'val_ppl': _bc.get('val_ppl', float('nan')),
            'bpc': _bc.get('bpc', float('nan')),
            'gahwoek_gap': _bc.get('gahwoek_gap', float('nan')),
            'rare_entropy_jamo': float('nan'),
            'dist_back': _bc.get('dist_back', float('nan')),
            'oov_rate': 0.0}
print(f"[BASE-IMPORT] BPC={BASE_ROW['bpc']:.4f} | 음절 acc 평가 패스 실행...")
BASE_ROW.update(eval_base_accs(_bc['model_state']))
print(f"[BASE-ACC] cho={BASE_ROW['cho_acc']:.4f} jung={BASE_ROW['jung_acc']:.4f} "
      f"jong={BASE_ROW['jong_acc']:.4f} syl={BASE_ROW['syl_acc']:.4f}")

# ── 메인 ──
all_results = {}
for _ti, (_tname, _mode) in enumerate(JAMO_TRACKS):
    _p = _ckpt_path(_tname)
    if os.path.exists(_p):
        all_results[_tname] = _result_from_ckpt(_tname, _p)
    else:
        all_results[_tname] = run_experiment(_tname, _mode, run_verify=(_ti == 0))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# [SECTION 10] 출력 — 자모 head 판정
# ============================================================
import json
base_bpc = BASE_ROW['bpc']
base_ce = BASE_ROW['val_ce']

print(f"\n\n{'='*140}")
print("GLIM2 05 — 자모 분해 출력 head (전공간 NLL = base CE와 동일 단위, 50M EP1, float body)")
print(f"{'='*140}\n")
print(f"{'Track':<12} {'HeadP':>9} {'ValCE':>8} {'ValPPL':>8} {'BPC':>8} {'ΔBPC':>8} "
      f"{'cho':>7} {'jung':>7} {'jong':>7} {'syl':>7} {'type':>7} {'nh':>7} "
      f"{'GahGap':>8} {'OOV%':>7} {'DIV':>4}")
print('-' * 140)
def _prow(r):
    d = r['bpc'] - base_bpc
    dtxt = '--' if r['track'] == 'base(float)' else f"{d:+.4f}"
    oov = r.get('oov_rate', float('nan'))
    print(f"{r['track']:<12} {r['head_params']:>9,} {r['val_ce']:>8.4f} {r['val_ppl']:>8.2f} "
          f"{r['bpc']:>8.4f} {dtxt:>8} {r['cho_acc']:>7.4f} {r['jung_acc']:>7.4f} "
          f"{r['jong_acc']:>7.4f} {r['syl_acc']:>7.4f} {r['type_acc']:>7.4f} {r['nh_acc']:>7.4f} "
          f"{r['gahwoek_gap']:>8.4f} {oov*100:>6.2f}% {str(bool(r.get('diverged', False)))[0]:>4}")
_prow(BASE_ROW)
for _tname, _ in JAMO_TRACKS:
    _prow(all_results[_tname])

print(f"\n[판정 — 사전 등록 기준]")
_ji = all_results.get('jamo_indep', {})
_jc = all_results.get('jamo_chain', {})
if _jc:
    d = _jc['val_ce'] - base_ce
    ok = (not _jc['diverged']) and d <= 0.05
    print(f"  jamo_chain ΔCE={d:+.4f} → "
          f"{'자모 조립 분포가 vocab softmax 대체 가능 — 출력부 글림 구조 정합 첫 성공' if ok else '기준(+0.05) 미달 — vocab head 유지, 원인 분해 필요'}")
if _ji and _jc:
    gap = _ji['val_ce'] - _jc['val_ce']
    print(f"  음절 내부 의존의 가격 (indep − chain) = {gap:+.4f} nats "
          f"({'의존 실재 — chain 필수' if gap > 0.01 else '독립 근사로 충분'})")
for _tname, _ in JAMO_TRACKS:
    r = all_results[_tname]
    if not math.isnan(r.get('oov_rate', float('nan'))):
        print(f"  {_tname} OOV 방출률 = {r['oov_rate']:.4%} "
              f"({'건강' if r['oov_rate'] < OOV_HEALTH_LINE else '불안정'})")

output = {'glim2_05': all_results, 'base_float': BASE_ROW,
          'note': ('GLIM2-05 = jamo-factorized output head. Full-event-space NLL '
                   '(type gate + nonhangul head + cho/jung/jong), directly comparable '
                   'to base vocab CE. chain = chain-rule (no independence assumption). '
                   'OOV emission rate = health metric at EP1.')}
with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2, default=float)
print(f"[SAVE] {RESULTS_PATH}")
