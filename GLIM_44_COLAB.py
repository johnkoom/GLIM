# ============================================================
# GLIM 44 — 표준 스택 대조 커브 (char-level Transformer, 43b와 동일 잣대)
# ============================================================
# 질문: 글림 스택(58비트+MLP1+RWKV)의 데이터 스케일링 곡선은 표준 스택
#   (nn.Embedding 룩업 + Transformer)과 절편이 다른가, 기울기가 다른가?
#   - 평행 이동(절편) = 글림은 효율 기술
#   - 벌어지는/좁혀지는 기울기 = 스케일링 거동 자체가 다름 (패러다임 신호)
#
# 공정성 설계 (사전 등록):
#   같은 것: 코퍼스 4 prefix(50/100/200/400M), 공통 val(43b와 동일 구간),
#     vocab(200M 기준 동일 char2idx), stride/배치토큰/스텝 수, label smoothing,
#     시드(1043/2043), RareEnt 풀, DistPred 시퀀스, 12 프롬프트, BPC 계산식.
#   다른 것: 모델 스택 + 그 스택의 표준 레시피.
#     Transformer: 6L, d=512, 8헤드, FFN 4×, pre-LN, tied embedding (GPT-2 표준),
#     학습 포지션 임베딩(256), LR 6e-4 (트랜스포머 관례값 — LR을 글림 값 8e-4로
#     강제하는 것이 오히려 편향. 각 스택이 자기 정석으로 싸움).
#   파라미터: ~20.3M (글림 20.26M와 ±1% — tied emb 덕에 자연 매칭).
#   char-level 유지 이유: BPE를 넣으면 토크나이저 변수가 추가돼 1변수 비교가
#   깨짐. BPE 대조는 v45로 분리.
#
# 판정 (사전 등록):
#   d_k = BPC_tf(k) − BPC_glim(k), k ∈ {50,100,200,400M}. spread = max−min.
#   - spread < 0.02 = 평행 (절편 차이만 — 효율 프레임)
#   - 3개 인접 구간 단조 + spread ≥ 0.05 = 기울기 차이 (스케일링 거동 상이)
#   - 그 외 = 애매 → v45(BPE/시드 추가)로
#   부호 주의: d>0 = 글림 우세, d<0 = 트랜스포머 우세. 어느 쪽이든 데이터가 답.
#
# 덤 지표: 트랜스포머 tok_emb에도 GahGap 측정 — 룩업 테이블이 가획 구조를
#   자발 조직하는가(글림은 공짜 시작) — 서사용 대조.
# 출력: 드라이브의 glim43b_results.json 자동 로드 → 4점 병렬표 + 기울기 차 + 판정.
# ============================================================

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    print("google.colab unavailable; skipping Drive mount.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
SAVE_DIR = '/content/drive/MyDrive/'
RESULTS_PATH = SAVE_DIR + 'glim44_results.json'
GLIM43B_JSON = SAVE_DIR + 'glim43b_results.json'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16

from contextlib import nullcontext
def autocast_ctx():
    if USE_AMP:
        return torch.amp.autocast(device_type='cuda', dtype=AMP_DTYPE)
    return nullcontext()

# ── 하이퍼파라미터 (43b와 동일 regime — 모델 스택 관련만 상이) ──
SEQ_LEN = 256
BATCH_SIZE = 512
TRAIN_STRIDE = 8
EPOCHS = 1
LR = 6e-4                  # 트랜스포머 표준 레시피 (헤더 참조)
HIDDEN = 512
N_LAYERS = 6
N_HEADS = 8
CORPUS_CHARS = 400_000_000
MAX_GRAD_NORM = 1.0
USE_COMPILE = True
SEED = 42
TRAIN_RNG_SEED = SEED + 1000
GEN_RNG_SEED = SEED + 2000

VOCAB_CHARS = 200_000_000
DATA_TRACKS = [
    ("data50M_ep1",   50_000_000),
    ("data100M_ep1", 100_000_000),
    ("data200M_ep1", 200_000_000),
    ("data400M_ep1", 400_000_000),
]

DIST_PRED_BATCHES = 8
DIST_PRED_RNG_SEED = SEED + 5000
DROPOUT = 0.1
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1
WARMUP_STEPS = 500
LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 2048
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40
RARE_TOKEN_FREQ_THRESHOLD = 5
RARE_TOKEN_SAMPLE_SIZE = 100
RARE_TOKEN_RNG_SEED = SEED + 3000
NATIVE_PAIR_RNG_SEED = SEED + 4000

# GahGap 계산에 필요한 자모 리스트 (인코더 없이 이 둘만)
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']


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
# (v44: 트랜스포머 베이스라인 — struct table 불필요. vocab/val/rare 풀은 43b와 동일 절차)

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



def measure_gahwoek_cosine(model, char2idx):
    """가획 close cosine과 random far cosine의 gap을 함께 측정한다.

    가획 관계 초성쌍 4개: (ㄱ,ㅋ), (ㄷ,ㅌ), (ㅂ,ㅍ), (ㅈ,ㅊ)
    받침 없는 21 모음 모두 결합 → 4 × 21 = 84 음절쌍
    각 쌍에 대해 embed_for_metric(룩업 테이블 행)의 cosine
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
            emb = model_raw.embed_for_metric(ids_t)  # (N, 2, HIDDEN)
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
# [SECTION M] 표준 Transformer LM (GPT-2 미니 관례 구성)
# ============================================================
class TFBlock(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(DROPOUT)
        self.nh = nh

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.nh, D // self.nh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=DROPOUT if self.training else 0.0)
        a = a.transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(a))
        h2 = self.ln2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h2))))
        return x


class TFLM(nn.Module):
    """char-level 표준 스택: nn.Embedding 룩업 + Transformer + tied head."""
    def __init__(self, vocab_size):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, HIDDEN)
        self.pos_emb = nn.Embedding(SEQ_LEN, HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList([TFBlock(HIDDEN, N_HEADS) for _ in range(N_LAYERS)])
        self.ln_f = nn.LayerNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight        # tied (GPT-2 표준)

    def forward(self, char_ids):
        B, T = char_ids.shape
        assert T <= SEQ_LEN
        pos = torch.arange(T, device=char_ids.device)
        x = self.drop(self.tok_emb(char_ids) + self.pos_emb(pos)[None])
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))

    def embed_for_metric(self, ids_t):
        """GahGap용: (N, 2) id쌍 → (N, 2, HIDDEN) — 룩업 테이블 행 그대로."""
        return self.tok_emb(ids_t)


def make_lr_lambda():
    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return step / max(1, WARMUP_STEPS)
        progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return lr_lambda


def compute_ce(logits, targets, label_smoothing=0.0):
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        label_smoothing=label_smoothing,
    )


def reset_runtime_rng(seed, label):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[RNG] {label}: seed={seed}")


# ── 생성 (windowed stateless — 트랜스포머는 state-passing 없음) ──
@torch.no_grad()
def generate_text(prompt, target_model, max_new=GEN_MAX_NEW_TOKENS,
                  temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    model_raw = target_model._orig_mod if hasattr(target_model, '_orig_mod') else target_model
    model_raw.eval()
    text_gen = list(prompt)
    unk_id = char2idx.get('<UNK>', 0)
    for _ in range(max_new):
        ids = [char2idx.get(c, 0) for c in text_gen[-SEQ_LEN:]]
        ids_t = torch.tensor([ids], device=DEVICE)
        with autocast_ctx():
            logits = model_raw(ids_t)
        nl = logits[0, -1].float().clone()
        nl[unk_id] = -1e9
        nl = nl / max(temperature, 1e-6)
        vals, top_ids = torch.topk(nl, min(top_k, nl.numel()))
        probs = torch.softmax(vals, dim=-1)
        chosen = top_ids[torch.multinomial(probs, 1)].item()
        ch = idx2char.get(chosen, ' ')
        text_gen.append(' ' if ch == '<UNK>' else ch)
    return ''.join(text_gen)


def run_generation_suite(target_model, label=""):
    print(f"\n{'='*60}\n[GEN-{label}] 장르별 생성 (windowed)\n{'='*60}")
    samples = {}
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] {prompt}\n" + "-" * 40)
        text = generate_text(prompt, target_model)
        print(text)
        samples[prompt] = text
    return samples


# ============================================================
# [SECTION R] 트랙 실행
# ============================================================
def _ckpt_path(track):
    return SAVE_DIR + f'glim44_tf_{track}.pt'


def run_experiment(track, data_chars):
    track_info = activate_data_track(track, data_chars)
    print(f"\n\n{'#'*70}\n# EXPERIMENT: glim44-tf/{track} "
          f"(data={track_info['actual_chars']:,}, steps={total_steps:,})\n{'#'*70}")

    reset_runtime_rng(SEED, f"glim44/{track}/model-init")
    raw_model = TFLM(VOCAB_SIZE).to(DEVICE)
    total_params = sum(p.numel() for p in raw_model.parameters())
    print(f"[CONFIG] TFLM 6L d512 h8 ffn4x tied | Params: {total_params:,}")

    reset_runtime_rng(TRAIN_RNG_SEED + 1, f"glim44/{track}/train")   # 43b와 동일 1043
    train_model = torch.compile(raw_model) if (USE_COMPILE and hasattr(torch, 'compile')) else raw_model
    opt = torch.optim.AdamW(train_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda())
    run_scaler = torch.amp.GradScaler('cuda', enabled=USE_SCALER) if USE_SCALER else None

    np.random.seed(TRAIN_RNG_SEED + 1)
    train_starts_local = train_starts.copy()
    np.random.shuffle(train_starts_local)

    raw_model.train()
    total_ce, total_raw_ce, count = 0.0, 0.0, 0
    for i in range(0, len(train_starts_local), BATCH_SIZE):
        x, y = pack_batch(train_starts_local[i:i + BATCH_SIZE], train_ids)
        with autocast_ctx():
            logits = train_model(x)
            ce_loss = compute_ce(logits, y, label_smoothing=LABEL_SMOOTHING)
        opt.zero_grad(set_to_none=True)
        if USE_SCALER:
            run_scaler.scale(ce_loss).backward()
            run_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), MAX_GRAD_NORM)
            run_scaler.step(opt)
            run_scaler.update()
        else:
            ce_loss.backward()
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), MAX_GRAD_NORM)
            opt.step()
        scheduler.step()
        total_ce += ce_loss.item()
        with torch.no_grad():
            total_raw_ce += compute_ce(logits.detach().float(), y).item()
        count += 1
        b = i // BATCH_SIZE
        if b % LOG_EVERY == 0:
            print(f"[glim44-{track}] B {b}/{n_batches} | CE: {ce_loss.item():.4f}")
        if b > 0 and b % MINI_VAL_EVERY == 0:
            raw_model.eval()
            mce, mc = 0.0, 0
            mi = np.random.choice(len(val_starts), min(MINI_VAL_SAMPLES, len(val_starts)), replace=False)
            with torch.no_grad():
                for j in range(0, len(mi), BATCH_SIZE):
                    vx, vy = pack_batch(val_starts[mi[j:j+BATCH_SIZE]], val_ids)
                    with autocast_ctx():
                        mce += compute_ce(train_model(vx), vy).item()
                    mc += 1
            print(f"  [MiniVal-glim44-{track}] vocabCE: {mce/max(mc,1):.4f}")
            raw_model.train()

    raw_model.eval()
    vt, vc = 0.0, 0
    vs = np.random.choice(len(val_starts), min(50000, len(val_starts)), replace=False)
    with torch.no_grad():
        for j in range(0, len(vs), BATCH_SIZE):
            vx, vy = pack_batch(val_starts[vs[j:j+BATCH_SIZE]], val_ids)
            with autocast_ctx():
                vt += compute_ce(train_model(vx), vy).item()
            vc += 1
    avg_val_ce = vt / max(vc, 1)
    val_ppl = math.exp(min(avg_val_ce, 20))
    val_bpc = avg_val_ce / math.log(2.0)
    print(f"\n[RESULT-glim44-{track}] Train raw: {total_raw_ce/max(count,1):.4f} | "
          f"Val CE: {avg_val_ce:.4f} | PPL: {val_ppl:.2f} | BPC: {val_bpc:.4f}")

    g_close, g_far, g_gap = measure_gahwoek_cosine(raw_model, char2idx)
    rare_e = measure_rare_token_entropy(raw_model, RARE_TOKEN_IDS, RARE_TOKEN_MODE)
    d_f, d_m, d_b = measure_distance_predictability(raw_model)

    res = {'experiment_name': f'glim44_tf_{track}', 'track': track,
           'data_chars': track_info['actual_chars'], 'train_windows': track_info['train_windows'],
           'total_steps': int(total_steps), 'params': total_params,
           'train_ce_raw': total_raw_ce / max(count, 1),
           'val_ce': avg_val_ce, 'val_ppl': val_ppl, 'bpc': val_bpc,
           'gahwoek_cos': g_close, 'gahwoek_far_cos': g_far, 'gahwoek_gap': g_gap,
           'rare_entropy': rare_e, 'dist_front': d_f, 'dist_mid': d_m, 'dist_back': d_b}
    save = dict(res)
    save['model_state'] = raw_model.state_dict()
    torch.save(save, _ckpt_path(track))
    print(f"[SAVE-glim44-{track}] {_ckpt_path(track)}")

    reset_runtime_rng(GEN_RNG_SEED + 1, f"glim44/{track}/generation")  # 43b와 동일 2043
    res['samples'] = run_generation_suite(train_model, label=f"glim44-{track}")
    return res


def _result_from_ckpt(track, path):
    ckpt = torch.load(path, map_location='cpu')
    print(f"[SKIP] {track}: {path}")
    keys = ['experiment_name', 'track', 'data_chars', 'train_windows', 'total_steps',
            'params', 'train_ce_raw', 'val_ce', 'val_ppl', 'bpc', 'gahwoek_cos',
            'gahwoek_far_cos', 'gahwoek_gap', 'rare_entropy', 'dist_front',
            'dist_mid', 'dist_back']
    out = {k: ckpt.get(k, float('nan')) for k in keys}
    out['samples'] = {}
    return out


all_results = {}
for _tname, _chars in DATA_TRACKS:
    _p = _ckpt_path(_tname)
    all_results[_tname] = _result_from_ckpt(_tname, _p) if os.path.exists(_p) \
        else run_experiment(_tname, _chars)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# [SECTION O] 출력 — 43b 병렬 비교 + 사전 등록 판정
# ============================================================
import json
TRACK_ORDER = [n for n, _ in DATA_TRACKS]

print(f"\n\n{'='*130}")
print("GLIM 44 — Transformer 표준 스택 스케일링 커브 (43b 동일 잣대)")
print(f"{'='*130}\n")
print(f"{'Track':<14} {'DataM':>6} {'Params':>12} {'TrainRaw':>9} {'ValCE':>8} "
      f"{'ValPPL':>7} {'BPC':>8} {'GahGap':>8} {'RareEnt':>8} {'DistF':>8} {'DistB':>8}")
print('-' * 130)
for t in TRACK_ORDER:
    r = all_results[t]
    print(f"{t:<14} {r['data_chars']/1e6:>6.0f} {r['params']:>12,} "
          f"{r['train_ce_raw']:>9.4f} {r['val_ce']:>8.4f} {r['val_ppl']:>7.2f} "
          f"{r['bpc']:>8.4f} {r['gahwoek_gap']:>8.4f} {r['rare_entropy']:>8.4f} "
          f"{r['dist_front']:>8.4f} {r['dist_back']:>8.4f}")

# ── 43b 병렬 비교 ──
if os.path.exists(GLIM43B_JSON):
    g43 = json.load(open(GLIM43B_JSON, encoding='utf-8'))['v43_result']
    print(f"\n{'='*130}")
    print("GLIM(RWKV+58bit, 43b) vs Transformer(lookup, 44) — BPC 병렬")
    print(f"{'='*130}")
    print(f"{'Track':<14} {'GLIM BPC':>10} {'TF BPC':>10} {'d=TF-GLIM':>11}  "
          f"{'GLIM GahGap':>12} {'TF GahGap':>10}  {'GLIM RareEnt':>13} {'TF RareEnt':>11}")
    print('-' * 130)
    ds = []
    for t in TRACK_ORDER:
        gb = g43[t]['bpc']; tb = all_results[t]['bpc']; d = tb - gb
        ds.append(d)
        print(f"{t:<14} {gb:>10.4f} {tb:>10.4f} {d:>+11.4f}  "
              f"{g43[t]['gahwoek_gap']:>12.4f} {all_results[t]['gahwoek_gap']:>10.4f}  "
              f"{g43[t]['rare_entropy']:>13.4f} {all_results[t]['rare_entropy']:>11.4f}")
    spread = max(ds) - min(ds)
    diffs = [ds[i+1] - ds[i] for i in range(3)]
    monotone = all(x > 0 for x in diffs) or all(x < 0 for x in diffs)
    print(f"\n[판정] d 4점 = {['%+.4f' % x for x in ds]} | spread={spread:.4f} | "
          f"인접 Δd={['%+.4f' % x for x in diffs]}")
    if spread < 0.02:
        verdict = "평행 — 절편 차이만. 글림 이득/손실은 효율 프레임 (기울기 동일)."
    elif monotone and spread >= 0.05:
        direction = "글림 우세 확대" if diffs[0] > 0 else "트랜스포머 우세 확대"
        verdict = f"기울기 차이 — 스케일링 거동 상이 ({direction}). 패러다임 신호, v45(BPE/시드)로 확증."
    else:
        verdict = "애매 — 단조 아님 또는 spread 0.02~0.05. v45에서 BPE/멀티시드로 재판정."
    print(f"[판정] {verdict}")
else:
    verdict = "glim43b_results.json 없음 — 병렬 비교 생략"
    print(f"[WARN] {verdict}")

output = {'glim44_tf': all_results, 'verdict': verdict,
          'config': {'lr': LR, 'layers': N_LAYERS, 'hidden': HIDDEN, 'heads': N_HEADS,
                     'tied_emb': True, 'seq': SEQ_LEN, 'stride': TRAIN_STRIDE},
          'note': ('v44 = char-level transformer baseline on identical data/eval as 43b. '
                   'Pre-registered: spread<0.02 parallel(intercept) / monotone & >=0.05 slope.')}
with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2, default=float)
print(f"[SAVE] {RESULTS_PATH}")
