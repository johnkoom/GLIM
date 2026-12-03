# ============================================================
# GLIM 30 — 임베딩 베이스라인 비교 (검증 실험)
# ============================================================
# 목적: v29의 의미 추론 능력이 진짜 글림 임베딩 덕분인지 검증
#
# 4개 베이스라인 (한 파일, EP1씩 순차 학습):
#   1. glim         — struct_table[id] → 71d → MLP → 512d (현재 v29 방식)
#   2. lm_matched   — nn.Embedding(V, 64) → Linear(64, 512) (파라미터 매칭)
#   3. lm_standard  — nn.Embedding(V, 512) (표준 LM, 파라미터 7배)
#   4. random       — 랜덤 71d 고정 피처 → MLP → 512d (글림 비트 자리에 노이즈)
#
# 변수 통제:
#   - 같은 코퍼스 / SEQ / BATCH / RWKV 6L / LIF / Dropout / Scheduler / 시드
#   - HAMMING_ALPHA = 0 (글림 비트가 임베딩 외 경로로 새는 것 차단)
#   - state-passing 셋 다 동일하게 켬
#
# 결과 비교:
#   - Val PPL (정량)
#   - 50개 동일 프롬프트 생성 (정성)
#   - 도메인 일관성, 토픽 유지력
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
# ── 전체 실험 히스토리 v1~v27 ──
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
# [v27.0] ★ 현재 — 글림식 임베딩 + LIF + RWKV 6L (이 파일)
#         71d 구조 피처 → MLP(71→256→512) → LIF → RWKV.
#         **EP1 PPL 10.83** (50M 코퍼스, 20M params, 2114 vocab) ← 현재 최고.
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
#
# ============================================================
# ── v27 핵심 아이디어 (이 파일) ──
# ============================================================
#
# 기존 v2.2는 GLIM 비트 → 스파이크로 바로 넣어서 구조는 잡았지만 의미를 못 찾음.
# 기존 v26은 임베딩으로 의미는 잡았지만 GLIM이 기여한 게 없음.
# v27: GLIM 비트의 구조 정보 전부를 활용하는 "글림식 임베딩" 함수로
# 의미가 담긴 벡터를 생성 → 스파이크 네트워크(LIF + RWKV)에 입력.
#
# 글림식 임베딩이란:
#   nn.Embedding 룩업 테이블(ID→벡터)이 아니라,
#   GLIM 58비트로부터 추출한 71차원 구조 피처를 입력으로 받아
#   벡터를 "계산"하는 학습 가능한 MLP.
#   58비트 안의 구조 정보를 차원별로 학습:
#     - 비트 유사성 (가획 관계: ㄱ↔ㅋ↔ㄲ)
#     - 초중종성 위치 구분
#     - 모음 방향성 (ㅏ→우, ㅓ→좌, ㅗ→상, ㅜ→하)
#     - 복합모음/복합종성 구조
#     - 전체 비트 패턴
#
# 데이터 흐름:
#   한글 → GLIM 58비트 → 71d 구조 피처 → MLP(71→256→512) → LayerNorm
#     → LIF (membrane potential, spk 버림) → RWKV 6L → LM Head
#
# v2.2 대비 변경:
#   - fc_enc(11→512) 대신 글림식 임베딩(71→256→512)
#   - 스파이크 입력이 11채널 시계열이 아니라 음절 단위 벡터
#   - LIF가 시간축 스파이크가 아니라 음절 시퀀스를 처리 (leaky integrator 역할)
#   - 가획/FiLM 별도 주입 불필요 (임베딩이 이미 포함)
#
# Loss: CrossEntropy + α × Hamming Distance Penalty (α=0.1)
#   예측이 구조적으로 가까우면(가획/방향 대칭) 낮은 벌점, 멀면 높은 벌점.
#
# ============================================================
# ── 2026-04-14 옵티마이저 버그 수정 ──
# ============================================================
# 증상: EP1 PPL 10.83 → EP4 PPL 14.88로 degraded (50M 코퍼스, 오버핏 아님).
# 원인: 체크포인트에 optimizer_state가 저장되지 않아 resume 시 Adam의
#       momentum/variance가 리셋됨. 학습된 모델에 fresh optimizer 적용 →
#       gradient 스케일 misalignment → 모델 파손.
# 조치:
#   - SAVE 시 'optimizer_state': opt.state_dict() 포함 (line ~757)
#   - RESUME 시 opt.load_state_dict(ckpt['optimizer_state']) 호출 (line ~653)
#   - RESUME_CKPT = None 세팅 (fresh EP1 재실행 대기)
# 참고: 이전 EP1 10.83 결과는 유효. fresh 재실행으로 EP1~EP5 깨끗하게 돌릴 것.
#
# ============================================================
# ── 다음 실험 대기열 ──
# ============================================================
# 1. v27 재실행 (EP1~EP5 풀로) ← 현재 대기
# 2. v27 튜닝 분기 (EP5 결과 보고 결정):
#    - RWKV decay 계수 튜닝
#    - LIF leak 상수 조정
#    - MLP 깊이 (71→256→384→512)
#    - 스케일업 (6L→8L, 512d→768d, 50M→200M corpus)
# 3. Mamba/SSM 백본 대체
# 4. GLIM 비트 기반 BPE (유니코드 대신 GLIM 비트 스트림 위 토큰화)
# 5. Deep 투사 심화 (A-2 계열, 4~6층 Residual MLP)
# 6. 외계인 신경망 (스파이킹, HTM) — 다 안 되면 그때
# ============================================================

import math
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import snntorch as snn
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "snntorch", "-q"])
    import snntorch as snn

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
# v30은 베이스라인별로 'glim30_{emb_type}_ep1.pt' 자동 저장 (SAVE_DIR 사용)
# v29의 SAVE_PATH/LATEST_SAVE_PATH/RESUME_CKPT는 EP1-only 비교 실험에서 불필요.

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=USE_SCALER) if USE_SCALER else None

from contextlib import nullcontext
def autocast_ctx():
    if USE_AMP:
        return torch.amp.autocast(device_type='cuda', dtype=AMP_DTYPE)
    return nullcontext()

# ── 하이퍼파라미터 ──
SEQ_LEN = 64
BATCH_SIZE = 2048
EPOCHS = 1                # 베이스라인 비교용: EP1만
LR = 8e-4
HIDDEN = 512
N_LAYERS = 6
LIF_BETA = 0.85
CORPUS_CHARS = 50_000_000
MAX_GRAD_NORM = 1.0
HAMMING_ALPHA = 0.0       # 베이스라인 비교: 글림 비트가 임베딩 외 경로로 새는 거 차단
USE_COMPILE = True
SEED = 42                 # 모든 베이스라인 동일 시드
TRAIN_RNG_SEED = SEED + 1000  # verify/model init 이후 학습 난수 흐름 재고정
GEN_RNG_SEED = SEED + 2000    # 생성 샘플링 난수 흐름 재고정

# ── 베이스라인 4종 ──
BASELINES = ["glim", "lm_matched", "lm_standard", "random"]
LM_MATCHED_DIM = 64       # nn.Embedding(V, 64) + Linear(64, 512) — 파라미터 매칭용

# ── 정규화 (2026-04-21 과적합 대책) ──
DROPOUT = 0.1
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1
WARMUP_STEPS = 500  # cosine scheduler warmup

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 8192
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40
RWKV_SCAN_CHUNK = 8
STATE_PASSING_GEN = True
GEN_COMPARE_STATELESS = False
GEN_LOG_STATE_NORMS = True
STATE_NORM_LOG_STEPS = (0, 1, 5, 10, 20, 50, 100)
STATE_NORM_LOG_PROMPT_LIMIT = 2

PROMPTS = [
    # ── 시/문학 ──
    "봄비가 내리는 저녁",
    "창문에 맺힌 물방울이",
    "너 없는 방 안에서",
    "달빛이 강물 위에",
    "낙엽이 바람에 흩날리며",
    "첫눈이 내리던 그날",
    "바다가 보이는 작은 마을에",
    "새벽녘 안개 속을 걷다",
    "꽃이 지는 계절이 오면",
    "별이 쏟아지는 밤하늘 아래",
    # ── 일상/대화 ──
    "오늘 아침에 일어나니",
    "엄마가 전화를 걸어왔다",
    "퇴근길에 비가 내려서",
    "친구가 갑자기 찾아와서",
    "냉장고를 열어보니 먹을 게",
    "버스를 놓쳐서 택시를",
    "카페에 앉아서 커피를",
    "주말에 뭐 할지 고민하다",
    "아이가 처음으로 걸음마를",
    "이사한 지 한 달이 지나",
    # ── 설명/지식 ──
    "한글은 세종대왕이 만든",
    "인공지능이란 컴퓨터가",
    "지구의 나이는 약",
    "김치는 배추를 소금에",
    "조선시대에는 과거시험을",
    "태양계에서 가장 큰 행성은",
    "한국 전쟁은 천구백오십년에",
    "물은 수소와 산소로",
    "피아노를 처음 배울 때",
    "서울의 인구는 약",
    # ── 감정/심리 ──
    "사랑한다는 말을 하지 못해",
    "눈물이 멈추지 않았다",
    "행복이란 무엇인지 모르겠다",
    "외로움은 밤이 깊을수록",
    "용기를 내어 한 발짝",
    "분노가 치밀어 올랐지만",
    "웃음 뒤에 감춘 슬픔이",
    "희망이 보이지 않는 날에도",
    # ── 서사/이야기 ──
    "서울의 새벽 지하철은",
    "옛날 옛적에 한 소년이",
    "그는 조용히 문을 열고",
    "전쟁이 끝난 후 마을은",
    "탐정은 단서를 발견하고",
    "할머니의 오래된 일기장을",
    "숲속에서 길을 잃은 아이는",
    # ── 논리/주장 ──
    "교육이 중요한 이유는",
    "환경을 보호하기 위해서는",
    "기술의 발전이 가져온",
    "민주주의의 핵심 가치는",
    "경제 성장과 행복의 관계는",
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

# 가획 관계
GAHWOEK = {
    'ㄱ': (0, 0), 'ㅋ': (0, 1), 'ㄲ': (0, 2),
    'ㄴ': (1, 0), 'ㄷ': (1, 1), 'ㅌ': (1, 2), 'ㄸ': (1, 3),
    'ㅁ': (2, 0), 'ㅂ': (2, 1), 'ㅍ': (2, 2), 'ㅃ': (2, 3),
    'ㅅ': (3, 0), 'ㅈ': (3, 1), 'ㅊ': (3, 2), 'ㅉ': (3, 3), 'ㅆ': (3, 4),
    'ㅇ': (4, 0), 'ㅎ': (4, 1),
    'ㄹ': (5, 0),
}

# 모음 방향성
VOWEL_DIRECTION = {
    'ㅏ': (0, 0, 0, 1), 'ㅐ': (0, 0, 0, 1), 'ㅑ': (0, 0, 0, 1), 'ㅒ': (0, 0, 0, 1),
    'ㅓ': (0, 0, 1, 0), 'ㅔ': (0, 0, 1, 0), 'ㅕ': (0, 0, 1, 0), 'ㅖ': (0, 0, 1, 0),
    'ㅗ': (1, 0, 0, 0), 'ㅛ': (1, 0, 0, 0),
    'ㅜ': (0, 1, 0, 0), 'ㅠ': (0, 1, 0, 0),
    'ㅘ': (1, 0, 0, 1), 'ㅙ': (1, 0, 0, 1), 'ㅚ': (1, 0, 0, 0),
    'ㅝ': (0, 1, 1, 0), 'ㅞ': (0, 1, 1, 0), 'ㅟ': (0, 1, 0, 0),
    'ㅡ': (0, 0, 0, 0), 'ㅢ': (0, 0, 0, 0), 'ㅣ': (0, 0, 0, 0),
}

DOUBLE_CHO = {'ㄲ', 'ㄸ', 'ㅃ', 'ㅆ', 'ㅉ'}
COMPOUND_JONG_PARTS = {
    'ㄳ': ('ㄱ', 'ㅅ'), 'ㄵ': ('ㄴ', 'ㅈ'), 'ㄶ': ('ㄴ', 'ㅎ'),
    'ㄺ': ('ㄹ', 'ㄱ'), 'ㄻ': ('ㄹ', 'ㅁ'), 'ㄼ': ('ㄹ', 'ㅂ'),
    'ㄽ': ('ㄹ', 'ㅅ'), 'ㄾ': ('ㄹ', 'ㅌ'), 'ㄿ': ('ㄹ', 'ㅍ'),
    'ㅀ': ('ㄹ', 'ㅎ'), 'ㅄ': ('ㅂ', 'ㅅ'),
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

def decompose_syllable(char):
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    return (CHOSUNG_LIST[code // (21 * 28)],
            JUNGSUNG_LIST[(code % (21 * 28)) // 28],
            JONGSUNG_LIST[code % 28])


# ============================================================
# [SECTION 2] 글림식 구조 피처 테이블 구축
# ============================================================
# 58비트 외에 추가 구조 정보를 명시적 피처로 제공
#
# 피처 구성 (총 STRUCT_DIM 차원):
#   [0:58]  — GLIM 58비트 (고정, 이진)
#   [58:62] — 모음 방향성 (up, down, left, right)
#   [62:64] — 초성 가획 (group/5, level/4)
#   [64:66] — 종성 가획 (group/5, level/4)
#   [66]    — 쌍자음 여부
#   [67]    — 종성 유무
#   [68]    — 복합종성 여부
#   [69:71] — 모음 복합도 (단순/복합/이중 원핫)
#
# 총 71차원의 구조 피처 → 네트워크가 이걸 학습해서 HIDDEN차원 임베딩 생성

STRUCT_DIM = 71

def build_struct_feature(char):
    """한글 음절 → 71차원 구조 피처 벡터"""
    feat = [0.0] * STRUCT_DIM

    # 비한글
    if not (len(char) == 1 and '\uAC00' <= char <= '\uD7A3'):
        return feat

    # 58비트
    bits = encode_syllable_58bit(char)
    if bits is None:
        return feat
    feat[0:58] = bits

    result = decompose_syllable(char)
    if not result:
        return feat
    cho, jung, jong = result

    # 모음 방향성 [58:62]
    direction = VOWEL_DIRECTION.get(jung, (0, 0, 0, 0))
    feat[58] = float(direction[0])  # up
    feat[59] = float(direction[1])  # down
    feat[60] = float(direction[2])  # left
    feat[61] = float(direction[3])  # right

    # 초성 가획 [62:64]
    if cho in GAHWOEK:
        g, l = GAHWOEK[cho]
        feat[62] = g / 5.0
        feat[63] = l / 4.0

    # 종성 가획 [64:66]
    if jong and jong in GAHWOEK:
        g, l = GAHWOEK[jong]
        feat[64] = g / 5.0
        feat[65] = l / 4.0
    elif jong and jong in COMPOUND_JONG_PARTS:
        # 복합종성: 첫 번째 자음의 가획
        parts = COMPOUND_JONG_PARTS[jong]
        if parts[0] in GAHWOEK:
            g, l = GAHWOEK[parts[0]]
            feat[64] = g / 5.0
            feat[65] = l / 4.0

    # 쌍자음 여부 [66]
    feat[66] = 1.0 if cho in DOUBLE_CHO else 0.0

    # 종성 유무 [67]
    feat[67] = 1.0 if jong else 0.0

    # 복합종성 여부 [68]
    feat[68] = 1.0 if (jong and jong in COMPOUND_JONG_PARTS) else 0.0

    # 모음 복합도 [69:71]
    simple_vowels = {'ㅏ', 'ㅓ', 'ㅗ', 'ㅜ', 'ㅡ', 'ㅣ'}
    compound_vowels = {'ㅐ', 'ㅔ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅢ'}
    double_vowels = {'ㅑ', 'ㅒ', 'ㅕ', 'ㅖ', 'ㅛ', 'ㅠ'}
    if jung in simple_vowels:
        feat[69] = 1.0
    elif jung in compound_vowels:
        feat[70] = 1.0
    # double_vowels → [69]=0, [70]=0 (별도 표현 또는 둘 다 0)

    return feat


def build_struct_table(char2idx):
    """vocab 전체의 구조 피처 테이블 (V, STRUCT_DIM)"""
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    table = torch.zeros(V, STRUCT_DIM, dtype=torch.float32)
    for idx in range(V):
        char = idx2char.get(idx, '')
        feat = build_struct_feature(char)
        table[idx] = torch.tensor(feat, dtype=torch.float32)
    hangul_count = (table[:, 0:58].abs().sum(dim=1) > 0).sum().item()
    print(f"[STRUCT] Structure feature table built! V={V}, dim={STRUCT_DIM}, hangul={hangul_count}")
    return table


# ============================================================
# [SECTION 3] HAMMING MATRIX
# ============================================================
# 모델 입력과 동일한 58비트 고정 구조 사용 (본체/regularizer 신호 일관성 유지).
# 이전: variable-length concat (초+중+종) → 본체 58비트와 불일치 문제
# 현재: encode_syllable_58bit() 기반으로 통일 + numpy 벡터화
def build_hamming_matrix(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    bit_arrays = np.zeros((V, TOTAL_BITS), dtype=np.float32)
    for idx in range(V):
        char = idx2char.get(idx, '')
        if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
            bits = encode_syllable_58bit(char)
            if bits is not None:
                bit_arrays[idx] = np.array(bits, dtype=np.float32)
    # 벡터화 해밍 거리: (V, 58) pairwise XOR via L1 distance
    bit_tensor = torch.from_numpy(bit_arrays)  # (V, 58)
    diff = (bit_tensor.unsqueeze(0) - bit_tensor.unsqueeze(1)).abs()  # (V, V, 58)
    H = diff.sum(-1) / float(TOTAL_BITS)
    print(f"[HAMMING] Matrix built! V={V}, bits={TOTAL_BITS} (58-bit fixed, vectorized)")
    return H


# ============================================================
# [SECTION 4] 글림식 임베딩 네트워크
# ============================================================
# 핵심: 룩업 테이블이 아니라 구조 피처를 입력으로 받아 벡터를 "계산"하는 함수.
# 같은 가획 관계의 자음(ㄱ↔ㅋ)은 비슷한 구조 피처를 가지므로
# 네트워크가 자연스럽게 비슷한 벡터를 생성.
# 학습하면서 의미에 도움 되는 구조는 강화되고 안 되는 건 약화됨.

class GLIMStructEmbedding(nn.Module):
    """GLIM 구조 피처 → 학습된 임베딩 벡터.

    일반 임베딩: ID → 룩업 → 벡터 (구조 무관)
    글림식 임베딩: 구조 피처 → 네트워크 → 벡터 (구조가 입력)

    구조:
    71차원 구조 피처 → Linear(71, 256) → GELU → Linear(256, 512) → LayerNorm
    2층 MLP로 구조 피처를 HIDDEN 차원으로 투사.
    """
    def __init__(self, struct_table):
        super().__init__()
        self.register_buffer('struct_table', struct_table)  # (V, 71)
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, 256),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(256, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(DROPOUT),
        )

    def forward(self, char_ids):
        """char_ids: (B, T) → (B, T, HIDDEN)"""
        feats = self.struct_table[char_ids]  # (B, T, 71)
        return self.net(feats)               # (B, T, HIDDEN)


class LMMatchedEmbedding(nn.Module):
    """nn.Embedding(V, 64) → Linear(64, 512). 파라미터 수 GLIM과 비슷."""
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, LM_MATCHED_DIM)
        self.proj = nn.Sequential(
            nn.Linear(LM_MATCHED_DIM, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(DROPOUT),
        )

    def forward(self, char_ids):
        return self.proj(self.emb(char_ids))


class LMStandardEmbedding(nn.Module):
    """nn.Embedding(V, HIDDEN). 표준 LM. 파라미터 7배 많음."""
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, HIDDEN)
        self.norm = nn.LayerNorm(HIDDEN)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, char_ids):
        return self.drop(self.norm(self.emb(char_ids)))


class RandomFeatureEmbedding(nn.Module):
    """랜덤 71d 고정 피처 + MLP. 글림 비트 자리에 노이즈를 넣는 비교군.

    같은 ID에 항상 같은 랜덤 벡터를 주되, 학습은 안 함 (register_buffer).
    이게 GLIM 임베딩과 비슷한 PPL을 내면 글림 비트의 음운 정보는 의미 없다는 뜻.
    """
    def __init__(self, vocab_size):
        super().__init__()
        # 고정 시드로 랜덤 테이블 생성 (재현성)
        gen = torch.Generator().manual_seed(123)
        random_table = torch.randn(vocab_size, STRUCT_DIM, generator=gen)
        self.register_buffer('random_table', random_table)
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, 256),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(256, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(DROPOUT),
        )

    def forward(self, char_ids):
        feats = self.random_table[char_ids]
        return self.net(feats)


def build_embedding(emb_type, vocab_size, struct_table):
    if emb_type == "glim":
        return GLIMStructEmbedding(struct_table)
    elif emb_type == "lm_matched":
        return LMMatchedEmbedding(vocab_size)
    elif emb_type == "lm_standard":
        return LMStandardEmbedding(vocab_size)
    elif emb_type == "random":
        return RandomFeatureEmbedding(vocab_size)
    else:
        raise ValueError(f"Unknown embedding type: {emb_type}")


# ============================================================
# [SECTION 5] RWKV + 스파이크 모델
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
        w_decay = torch.exp(torch.clamp(self.w, max=0.0)).to(dtype=x.dtype)

        for t in range(T):
            wk = torch.exp(torch.clamp(self.w + k[:, t, :], max=30.0)).to(dtype=x.dtype)
            out[:, t, :] = (a + wk * v[:, t, :]) / (b + wk + 1e-8)
            a = w_decay * a + wk * v[:, t, :]
            b = w_decay * b + wk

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

        w_decay = torch.exp(torch.clamp(w_work, max=0.0)).view(1, -1)
        new_a = w_decay * a + wk * v
        new_b = w_decay * b + wk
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
        decay = torch.exp(torch.clamp(self.w, max=0.0)).to(dtype=work_dtype)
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


class GLIM30Model(nn.Module):
    """베이스라인 비교 가능 LM. embedding_type으로 임베딩 분기.

    데이터 흐름:
    char_ids → [emb_type별 임베딩] → (B,T,512)
            → LIF 스파이크 뉴런
            → RWKV 6층
            → LM Head → logits
    """
    def __init__(self, vocab_size, struct_table, embedding_type="glim"):
        super().__init__()
        self.embedding_type = embedding_type

        # 임베딩: 베이스라인별 분기
        self.glim_emb = build_embedding(embedding_type, vocab_size, struct_table)

        # LIF 스파이크: 임베딩 벡터를 스파이크로 처리
        self.lif = snn.Leaky(beta=LIF_BETA)

        # RWKV 블록
        self.blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])

        # LM Head
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, char_ids):
        """
        char_ids: (B, T) — 음절 ID 시퀀스
        return: (B, T, V) — logits
        """
        B, T = char_ids.shape

        # 글림식 임베딩: 구조 피처 → 학습된 벡터
        h = self.glim_emb(char_ids)  # (B, T, HIDDEN)

        # LIF 스파이크: 시퀀스 방향으로 membrane potential 누적
        mem = self.lif.init_leaky().to(device=h.device, dtype=h.dtype)
        h_spike = torch.zeros_like(h)
        for t in range(T):
            _, mem = self.lif(h[:, t, :], mem)
            h_spike[:, t, :] = mem

        # RWKV
        states = h_spike
        for block in self.blocks:
            states = block(states)

        return self.head(states)

    def step_token(self, char_ids, lif_mem=None, rwkv_states=None):
        """생성용 1-token step. char_ids: (B, 1)"""
        h = self.glim_emb(char_ids).squeeze(1)  # (B, HIDDEN)

        if lif_mem is None:
            lif_mem = torch.zeros_like(h)
        _, lif_mem = self.lif(h, lif_mem)

        x_t = lif_mem
        if rwkv_states is None:
            rwkv_states = [None] * len(self.blocks)

        new_states = []
        for block, block_state in zip(self.blocks, rwkv_states):
            x_t, next_state = block.step(x_t, block_state)
            new_states.append(next_state)

        logits = self.head(x_t)
        return logits, lif_mem, new_states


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
    text = f.read(CORPUS_CHARS)

chars = sorted(set(text))
char2idx = {c: i + 1 for i, c in enumerate(chars)}
char2idx['<UNK>'] = 0
idx2char = {v: k for k, v in char2idx.items()}
VOCAB_SIZE = len(char2idx)

# 구조 피처 테이블
struct_table = build_struct_table(char2idx).to(DEVICE)
# NOTE: v30은 HAMMING_ALPHA=0 (글림 비트가 임베딩 외 경로로 새는 거 차단).
# build_hamming_matrix는 17MB 메모리만 잡고 안 쓰이므로 호출 생략.
# build_hamming_matrix/compute_hamming_penalty 함수는 향후 디버깅용으로 정의만 남김.

# ID 배열
text_ids = np.fromiter((char2idx.get(c, 0) for c in text), dtype=np.int64, count=len(text))
split_pos = int(len(text) * 0.9)
train_ids = text_ids[:split_pos]
val_ids = text_ids[split_pos:]

# Sliding window 방식 (26번과 동일)
train_starts = np.arange(len(train_ids) - SEQ_LEN, dtype=np.int64)
val_starts = np.arange(len(val_ids) - SEQ_LEN, dtype=np.int64)
print(f"[DATA] Train: {len(train_ids):,} | Val: {len(val_ids):,}")
print(f"[DATA] Train starts: {len(train_starts):,} | Val starts: {len(val_starts):,}")

def pack_batch(starts, ids_array):
    seq_len = SEQ_LEN + 1
    offsets = np.arange(seq_len, dtype=np.int64)
    idx = starts[:, None] + offsets[None, :]
    sequences = ids_array[idx]
    x = torch.tensor(sequences[:, :-1], device=DEVICE, dtype=torch.long)
    y = torch.tensor(sequences[:, 1:],  device=DEVICE, dtype=torch.long)
    return x, y


# ============================================================
# [SECTION 8] 장르별 생성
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


def _format_state_norms(lif_mem, rwkv_states):
    lif_norm = lif_mem.float().norm(dim=-1).mean().item() if lif_mem is not None else 0.0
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

    return lif_norm, _avg(prev_norms), _avg(a_norms), _avg(b_norms)


def _log_state_norms(step_idx, lif_mem, rwkv_states):
    lif_norm, prev_norm, a_norm, b_norm = _format_state_norms(lif_mem, rwkv_states)
    print(
        f"[STATE] step={step_idx:>3} | "
        f"lif={lif_norm:.3f} | prev_x={prev_norm:.3f} | a={a_norm:.3f} | b={b_norm:.3f}"
    )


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
        target_model = model  # global 폴백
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

    prompt_ids = [char2idx.get(c, 0) for c in text_gen]
    lif_mem = None
    rwkv_states = None
    next_logits = None

    for token_id in prompt_ids:
        ids_t = torch.tensor([[token_id]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            next_logits, lif_mem, rwkv_states = model_raw.step_token(ids_t, lif_mem, rwkv_states)

    if next_logits is None:
        seed_id = char2idx.get(' ', 0)
        ids_t = torch.tensor([[seed_id]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            next_logits, lif_mem, rwkv_states = model_raw.step_token(ids_t, lif_mem, rwkv_states)
        text_gen = [' ']

    if log_state_norms:
        _log_state_norms(0, lif_mem, rwkv_states)

    log_steps = set(STATE_NORM_LOG_STEPS)
    for step_idx in range(1, max_new + 1):
        chosen, next_char = _sample_next_char(next_logits[0], temperature, top_k)
        text_gen.append(next_char)

        ids_t = torch.tensor([[chosen]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            next_logits, lif_mem, rwkv_states = model_raw.step_token(ids_t, lif_mem, rwkv_states)

        if log_state_norms and step_idx in log_steps:
            _log_state_norms(step_idx, lif_mem, rwkv_states)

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
# [SECTION 9] 베이스라인 비교 학습
# ============================================================
SAVE_DIR = '/content/drive/MyDrive/'
RESULTS_PATH = SAVE_DIR + 'glim30_results.json'

n_batches = math.ceil(len(train_starts) / BATCH_SIZE)
total_steps = n_batches * EPOCHS

def reset_runtime_rng(seed, label):
    """모델 초기화/검증/생성 사이에서 난수 상태가 새지 않도록 명시적으로 재고정."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[RNG] {label}: seed={seed}")


def make_lr_lambda():
    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return step / max(1, WARMUP_STEPS)
        progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return lr_lambda


# ── RWKV 수치 검증 함수 (chunked scan ↔ naive, step ↔ forward) ──
# v29에서 가져온 검증 루틴. 첫 베이스라인에서만 1회 실행.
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
    """forward(parallel)와 step(recurrent)이 같은 시퀀스를 같은 출력으로 처리하는지 검증.

    state-passing 생성이 학습된 forward와 분포 어긋나면 silent drift 발생.
    """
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


# ── RWKV/LIF/Head 템플릿 가중치 (모든 베이스라인 공유) ──
# 코덱스 지적: 임베딩 모듈 크기가 달라서 동일 SEED여도 RNG가 다르게 소비되어
# RWKV 본체 가중치가 베이스라인마다 달라짐 → "임베딩만 다른 비교"가 깨짐.
# 해결: 템플릿 모델 1회 생성 → glim_emb 제외한 모든 파라미터 캡처 →
# run_baseline에서 모델 생성 후 RWKV+head 가중치를 템플릿으로 덮어씀.
print("\n[TEMPLATE] Building RWKV/LIF/Head reference state (cross-baseline consistency)...")
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
_template_model = GLIM30Model(VOCAB_SIZE, struct_table, embedding_type='glim').to(DEVICE)
RWKV_HEAD_TEMPLATE = {
    k: v.detach().cpu().clone()
    for k, v in _template_model.state_dict().items()
    if not k.startswith('glim_emb.')
}
print(f"[TEMPLATE] Captured {len(RWKV_HEAD_TEMPLATE)} non-embedding tensors "
      f"(blocks/head/lif). Embedding tensors will init per-baseline.")
del _template_model
if torch.cuda.is_available():
    torch.cuda.empty_cache()


def run_baseline(emb_type, run_verify=False):
    """단일 베이스라인 학습 EP1 + 평가 + 생성. 결과 dict 반환."""
    print(f"\n\n{'#'*70}")
    print(f"# BASELINE: {emb_type.upper()}")
    print(f"{'#'*70}")

    # 시드 고정 (모든 베이스라인 동일 출발)
    reset_runtime_rng(SEED, f"{emb_type}/model-init")

    # 모델 생성
    raw_model = GLIM30Model(VOCAB_SIZE, struct_table, embedding_type=emb_type).to(DEVICE)

    # ── RWKV/LIF/Head 가중치를 템플릿으로 덮어씀 ──
    # 모든 베이스라인이 임베딩만 다르고 본체는 비트 단위로 동일한 출발점을 가지도록 강제.
    current_state = raw_model.state_dict()
    overwritten = 0
    for k, v_cpu in RWKV_HEAD_TEMPLATE.items():
        if k in current_state:
            current_state[k] = v_cpu.to(DEVICE)
            overwritten += 1
    raw_model.load_state_dict(current_state)
    print(f"[TEMPLATE-APPLY] Overwrote {overwritten} non-embedding tensors from template.")

    # RWKV 검증 (첫 베이스라인에서만 — 구조 동일)
    if run_verify:
        _verify_rwkv_chunked_scan(raw_model)
        _verify_rwkv_step(raw_model)

    # verify 루틴은 torch.manual_seed(0)을 사용한다.
    # 학습 직전 다시 맞춰서 첫 베이스라인만 dropout/sampling RNG가 오염되는 문제를 막는다.
    reset_runtime_rng(TRAIN_RNG_SEED, f"{emb_type}/train")

    # torch.compile
    if USE_COMPILE and hasattr(torch, 'compile'):
        train_model = torch.compile(raw_model)
    else:
        train_model = raw_model

    opt = torch.optim.AdamW(train_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda())

    total_params = sum(p.numel() for p in raw_model.parameters())
    print(f"\n[START-{emb_type}]")
    print(f"  Params: {total_params:,}")
    print(f"  Batches/EP: {n_batches}")

    # 학습 데이터 셔플 (동일 시드 → 모든 베이스라인 같은 순서)
    np.random.seed(TRAIN_RNG_SEED)
    train_starts_local = train_starts.copy()
    np.random.shuffle(train_starts_local)

    # ── 학습 (EP1) ──
    raw_model.train()
    total_ce, count = 0.0, 0

    for i in range(0, len(train_starts_local), BATCH_SIZE):
        batch_starts = train_starts_local[i:i + BATCH_SIZE]
        x, y = pack_batch(batch_starts, train_ids)

        with autocast_ctx():
            logits = train_model(x)
            ce_loss = compute_ce(logits, y, label_smoothing=LABEL_SMOOTHING)
            loss = ce_loss  # HAMMING_ALPHA=0이므로 hamming 생략

        opt.zero_grad(set_to_none=True)
        if USE_SCALER:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), MAX_GRAD_NORM)
            opt.step()
        scheduler.step()

        total_ce += ce_loss.item()
        count += 1

        batch_idx = i // BATCH_SIZE
        if batch_idx % LOG_EVERY == 0:
            ppl = math.exp(min(ce_loss.item(), 20))
            print(f"[{emb_type}] B {batch_idx}/{n_batches} | CE: {ce_loss.item():.4f} | PPL: {ppl:.2f}")

        if batch_idx > 0 and batch_idx % MINI_VAL_EVERY == 0:
            raw_model.eval()
            mini_ce, mini_count = 0.0, 0
            mini_sample = min(MINI_VAL_SAMPLES, len(val_starts))
            mini_idx = np.random.choice(len(val_starts), mini_sample, replace=False)
            with torch.no_grad():
                for j in range(0, len(mini_idx), BATCH_SIZE):
                    mb_starts = val_starts[mini_idx[j:j+BATCH_SIZE]]
                    vx, vy = pack_batch(mb_starts, val_ids)
                    with autocast_ctx():
                        vlogits = train_model(vx)
                        vce = compute_ce(vlogits, vy)
                    mini_ce += vce.item()
                    mini_count += 1
            avg_mini = mini_ce / max(mini_count, 1)
            mini_ppl = math.exp(min(avg_mini, 20))
            print(f"  [MiniVal-{emb_type}] CE: {avg_mini:.4f} | PPL: {mini_ppl:.2f}")
            raw_model.train()

    # ── Full Validation ──
    raw_model.eval()
    val_ce_total, val_count = 0.0, 0
    val_sample_size = min(50000, len(val_starts))
    val_sample_idx = np.random.choice(len(val_starts), val_sample_size, replace=False)
    with torch.no_grad():
        for j in range(0, len(val_sample_idx), BATCH_SIZE):
            mb_starts = val_starts[val_sample_idx[j:j+BATCH_SIZE]]
            vx, vy = pack_batch(mb_starts, val_ids)
            with autocast_ctx():
                vlogits = train_model(vx)
                vce = compute_ce(vlogits, vy)
            val_ce_total += vce.item()
            val_count += 1
    avg_val_ce = val_ce_total / max(val_count, 1)
    val_ppl = math.exp(min(avg_val_ce, 20))
    avg_train_ce = total_ce / max(count, 1)

    print(f"\n[RESULT-{emb_type}] Train CE: {avg_train_ce:.4f} | Val CE: {avg_val_ce:.4f} | Val PPL: {val_ppl:.2f}")

    # ── 저장 ──
    save_path = SAVE_DIR + f'glim30_{emb_type}_ep1.pt'
    torch.save({
        'model_state': raw_model.state_dict(),
        'embedding_type': emb_type,
        'val_ce': avg_val_ce,
        'val_ppl': val_ppl,
        'train_ce': avg_train_ce,
        'params': total_params,
    }, save_path)
    print(f"[SAVE-{emb_type}] {save_path}")

    # ── 생성 (state-passing on, 50개 프롬프트) ──
    reset_runtime_rng(GEN_RNG_SEED, f"{emb_type}/generation")
    samples = run_generation_suite(1, target_model=train_model, label=emb_type)

    return {
        'emb_type': emb_type,
        'params': total_params,
        'train_ce': avg_train_ce,
        'val_ce': avg_val_ce,
        'val_ppl': val_ppl,
        'samples': samples,
    }


# ── 메인 루프: 4개 베이스라인 순차 실행 ──
all_results = {}
for idx, emb_type in enumerate(BASELINES):
    save_path_check = SAVE_DIR + f'glim30_{emb_type}_ep1.pt'
    if os.path.exists(save_path_check):
        # 이미 학습된 베이스라인은 스킵 (세션 끊김 대응)
        print(f"\n[SKIP] {emb_type} already trained at {save_path_check}")
        ckpt = torch.load(save_path_check, map_location='cpu')
        samples = {}
        if 'model_state' in ckpt:
            print(f"[SKIP-GEN] Reloading {emb_type} checkpoint for visual sample generation...")
            gen_model = GLIM30Model(VOCAB_SIZE, struct_table, embedding_type=emb_type).to(DEVICE)
            gen_model.load_state_dict(ckpt['model_state'])
            gen_model.eval()
            reset_runtime_rng(GEN_RNG_SEED, f"{emb_type}/skip-generation")
            samples = run_generation_suite(1, target_model=gen_model, label=f"{emb_type}-loaded")
            del gen_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"[SKIP-GEN] {emb_type} checkpoint has no model_state; samples omitted.")
        all_results[emb_type] = {
            'emb_type': emb_type,
            'params': ckpt.get('params', 0),
            'train_ce': ckpt.get('train_ce', 0.0),
            'val_ce': ckpt.get('val_ce', 0.0),
            'val_ppl': ckpt.get('val_ppl', 0.0),
            'samples': samples,
        }
        continue

    result = run_baseline(emb_type, run_verify=(idx == 0))
    all_results[emb_type] = result

    # GPU 메모리 정리
    torch.cuda.empty_cache()


# ============================================================
# [SECTION 10] 베이스라인 비교 표
# ============================================================
print(f"\n\n{'='*70}")
print(f"GLIM 30 — 임베딩 베이스라인 비교 (EP1)")
print(f"{'='*70}\n")
print(f"{'Baseline':<15} {'Params':>12} {'Train CE':>10} {'Val CE':>10} {'Val PPL':>10}")
print('-' * 70)
for emb_type in BASELINES:
    if emb_type not in all_results:
        continue
    r = all_results[emb_type]
    print(f"{emb_type:<15} {r['params']:>12,} {r['train_ce']:>10.4f} {r['val_ce']:>10.4f} {r['val_ppl']:>10.2f}")
print()
print("해석 가이드 (Val PPL 낮을수록 좋음):")
print("  [지지]")
print("    - glim < lm_matched, lm_standard, random → 글림 비트가 임베딩 substrate에 기여")
print("  [반증]")
print("    - glim ≈ random → 글림 비트의 음운 정보가 '고정 ID 피처+MLP'를 못 이김")
print("                       (MLP가 다 한 게 아니라, 음운 비트가 무작위 ID와 구별 안 됨)")
print("    - lm_matched ≤ glim → 같은 파라미터의 표준 LM 임베딩이 글림과 동등/우위")
print("    - lm_standard ≤ glim → 풀-임베딩 LM이 더 강함")
print("  [생성 품질도 함께 비교]")
print("    - PPL 비슷해도 산문/시 일관성 차이가 나면 임베딩 inductive bias의 정성적 증거")
print()

# JSON 저장
import json
with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)
print(f"[SAVE] All results → {RESULTS_PATH}")
