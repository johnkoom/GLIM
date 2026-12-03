# ============================================================
# GLIM v4.3 3-Phase Event Encoder + RWKV + State Passing + Syllable Mixer
# ============================================================
#
# 핵심:
# - 한 글자를 초성/중성/종성 3-phase dense event로 인코딩
# - "문자 내부는 SNN, 문자 간 문맥은 RWKV" 구조
#
# v4.3 변경점
# - RWKV state passing 추가
# - 연속 stream 학습으로 청크 간 기억 유지
# - row-internal shift로 타깃 경계 정리
# - LIF/RWKV/head 병목 시간 계측 추가
# - RWKV channel mixer를 ReLU MLP에서 Squared ReLU MLP로 교체
# - pooled syllable state 뒤에 residual syllable mixer 추가
#
# 구성:
# - GLIM 비트 인코딩 (초/중/종 분리)
# - LIF 이벤트 누적 (초성 -> 중성 -> 종성 순서)
# - RWKV backbone
# - Hamming penalty

import math
import os
import subprocess
import sys
import time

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
    print("⚠️ google.colab unavailable; Drive mount 생략.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# 기본 설정
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
SAVE_PATH = '/content/drive/MyDrive/glim_3phase_syllable_mixer_best.pt'
LATEST_SAVE_PATH = '/content/drive/MyDrive/glim_3phase_syllable_mixer_latest.pt'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PIN_MEMORY = DEVICE.type == 'cuda'
USE_AMP = DEVICE.type == 'cuda'
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=USE_SCALER) if USE_SCALER else None

from contextlib import nullcontext
def autocast_ctx():
    if USE_AMP:
        return torch.amp.autocast(device_type='cuda', dtype=AMP_DTYPE)
    return nullcontext()

SEQ_LEN = 64
BATCH_SIZE = 1024
EPOCHS = 5
LR = 8e-4
HIDDEN = 512
N_LAYERS = 6
LIF_BETA = 0.85
CORPUS_CHARS = 50_000_000
HAMMING_ALPHA = 0.1

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 8192
MAX_GRAD_NORM = 1.0
USE_COMPILE = True
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40
STATE_PASSING = True
PROFILE_TIMING = True

print(f"🔧 Device: {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# ============================================================
# [SECTION 1] GLIM ENCODER / 비트 정의
# ============================================================
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

CONSONANT_BITS = {
    'ㄱ': '1011', 'ㄲ': '10111011', 'ㄴ': '1110', 'ㄷ': '101110', 'ㄸ': '101110101110',
    'ㄹ': '1011101110', 'ㅁ': '11101110', 'ㅂ': '11111010', 'ㅃ': '1111101011111010',
    'ㅅ': '1111', 'ㅆ': '11111111', 'ㅇ': '0', 'ㅈ': '101111', 'ㅉ': '101111101111',
    'ㅊ': '11101111', 'ㅋ': '101011', 'ㅌ': '10111010', 'ㅍ': '10111110', 'ㅎ': '11100'
}

VOWEL_BITS = {
    'ㅏ': '1111', 'ㅐ': '111111', 'ㅑ': '11111111', 'ㅒ': '1111111111',
    'ㅓ': '1110', 'ㅔ': '111011', 'ㅕ': '11101110', 'ㅖ': '1110111011',
    'ㅗ': '1000', 'ㅘ': '10001111', 'ㅙ': '1000111111', 'ㅚ': '100011',
    'ㅛ': '10001000', 'ㅜ': '1001', 'ㅝ': '10011110', 'ㅞ': '1001111011',
    'ㅟ': '100111', 'ㅠ': '10011001', 'ㅡ': '10', 'ㅢ': '1011', 'ㅣ': '11'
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


def decompose_syllable(char):
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    return CHOSUNG_LIST[code // (21 * 28)], JUNGSUNG_LIST[(code % (21 * 28)) // 28], JONGSUNG_LIST[code % 28]


def get_jamo_bits(jamo, is_vowel=False):
    if is_vowel:
        return VOWEL_BITS.get(jamo, '')
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return ''


def char_to_glim_bits(char):
    if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
        result = decompose_syllable(char)
        if not result:
            return ''
        cho, jung, jong = result
        bits = get_jamo_bits(cho) + get_jamo_bits(jung, is_vowel=True)
        if jong:
            bits += get_jamo_bits(jong)
        return bits
    return ''


def direction_multilabel(jung):
    up = 1.0 if jung in {'ㅗ', 'ㅛ', 'ㅘ', 'ㅙ', 'ㅚ'} else 0.0
    down = 1.0 if jung in {'ㅜ', 'ㅠ', 'ㅝ', 'ㅞ', 'ㅟ'} else 0.0
    left = 1.0 if jung in {'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅝ', 'ㅞ'} else 0.0
    right = 1.0 if jung in {'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅘ', 'ㅙ'} else 0.0
    return [up, down, left, right]


# ============================================================
# [SECTION 2] 3-PHASE BIT TABLES
# ============================================================
_PUNCT_INDEX = {
    '.': 1, ',': 2, '?': 3, '!': 4, '(': 5,
    ')': 6, ':': 7, '\u318d': 8, '-': 9, '"': 10, "'": 11,
}


def build_phase_tables(char2idx):
    """각 문자를 초성/중성/종성 GLIM 비트의 고정 길이 float 벡터로 변환한다.

    초성 phase: [비트0, 비트1, ..., 비한글_flag]
    중성 phase: [비트0, 비트1, ..., UP, DOWN, LEFT, RIGHT]
    종성 phase: [종성존재_flag, 비트0, 비트1, ...]
    """
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}

    # phase별 최대 비트 길이 계산
    max_cho, max_jung, max_jong = 0, 0, 0
    for idx in range(V):
        char = idx2char.get(idx, '')
        if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
            result = decompose_syllable(char)
            if result:
                cho, jung, jong = result
                max_cho = max(max_cho, len(get_jamo_bits(cho)))
                max_jung = max(max_jung, len(get_jamo_bits(jung, is_vowel=True)))
                if jong:
                    max_jong = max(max_jong, len(get_jamo_bits(jong)))

    cho_dim = max_cho + 1    # +1: 비한글 flag
    jung_dim = max_jung + 4  # +4: 방향 (UP, DOWN, LEFT, RIGHT)
    jong_dim = max_jong + 1  # +1: 종성 존재 flag

    cho_table = torch.zeros(V, cho_dim, dtype=torch.float32)
    jung_table = torch.zeros(V, jung_dim, dtype=torch.float32)
    jong_table = torch.zeros(V, jong_dim, dtype=torch.float32)

    for idx in range(V):
        char = idx2char.get(idx, '')
        if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
            result = decompose_syllable(char)
            if not result:
                continue
            cho, jung, jong = result

            # 초성 비트
            bits = get_jamo_bits(cho)
            for j, b in enumerate(bits):
                cho_table[idx, j] = float(b)

            # 중성 비트 + 방향
            bits = get_jamo_bits(jung, is_vowel=True)
            for j, b in enumerate(bits):
                jung_table[idx, j] = float(b)
            dir_label = direction_multilabel(jung)
            for j, d in enumerate(dir_label):
                jung_table[idx, max_jung + j] = d

            # 종성
            if jong:
                jong_table[idx, 0] = 1.0  # 존재 flag
                bits = get_jamo_bits(jong)
                for j, b in enumerate(bits):
                    jong_table[idx, j + 1] = float(b)
        else:
            # 비한글: cho phase의 flag + 간단한 구두점 인덱스 비트
            cho_table[idx, max_cho] = 1.0  # 비한글 flag
            punct_idx = _PUNCT_INDEX.get(char, 0)
            for bit in range(min(max_cho, 10)):
                if punct_idx & (1 << bit):
                    cho_table[idx, bit] = 1.0

    print(f"🧱 3-Phase tables built! V={V}, cho={cho_dim}, jung={jung_dim}, jong={jong_dim}")
    return cho_table, jung_table, jong_table, cho_dim, jung_dim, jong_dim


# ============================================================
# [SECTION 3] HAMMING MATRIX
# ============================================================
def build_hamming_matrix(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    bit_strings = {}
    max_len = 0
    for idx in range(V):
        char = idx2char.get(idx, '')
        bits = char_to_glim_bits(char) if char else ''
        bit_strings[idx] = bits
        max_len = max(max_len, len(bits))
    if max_len == 0:
        max_len = 1
    H = torch.zeros(V, V, dtype=torch.float32)
    for i in range(V):
        bi = bit_strings[i].ljust(max_len, '0')
        for j in range(i + 1, V):
            bj = bit_strings[j].ljust(max_len, '0')
            dist = sum(a != b for a, b in zip(bi, bj)) / max_len
            H[i, j] = dist
            H[j, i] = dist
    print(f"📐 Hamming matrix built! V={V}, max_bits={max_len}")
    return H


# ============================================================
# [SECTION 4] RWKV BACKBONE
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

    def forward(self, x, state=None, return_state=False):
        B, T, D = x.shape
        xp = torch.zeros_like(x)

        if state is None:
            prev_x = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            a = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            b = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        else:
            prev_x, a, b = state

        xp[:, 0] = prev_x
        xp[:, 1:] = x[:, :-1]

        mr = torch.sigmoid(self.mu_r)
        mk = torch.sigmoid(self.mu_k)
        mv = torch.sigmoid(self.mu_v)

        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * xp))
        k = self.W_k(mk * x + (1 - mk) * xp)
        v = self.W_v(mv * x + (1 - mv) * xp)

        out = torch.zeros_like(x)
        w_decay = torch.exp(torch.clamp(self.w, max=0.0)).to(dtype=x.dtype)

        for t in range(T):
            wk = torch.exp(torch.clamp(self.w + k[:, t, :], max=30.0)).to(dtype=x.dtype)
            out[:, t, :] = (a + wk * v[:, t, :]) / (b + wk + 1e-8)
            a = w_decay * a + wk * v[:, t, :]
            b = w_decay * b + wk

        out = self.W_o(r * out)
        new_state = (x[:, -1], a, b)
        if return_state:
            return out, new_state
        return out


class SquaredReLU(nn.Module):
    def forward(self, x):
        return torch.relu(x).pow(2)


class RWKVBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            SquaredReLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x, state=None, return_state=False):
        tm_out, new_state = self.tm(self.ln1(x), state=state, return_state=True)
        x = x + tm_out
        x = x + self.cm(self.ln2(x))
        if return_state:
            return x, new_state
        return x


# ============================================================
# [SECTION 5] 3-PHASE MODEL
# ============================================================
class GLIM3PhaseLM(nn.Module):
    """GLIM v4.3: 3-Phase Event Encoder + RWKV.

    각 문자를 초/중/종 3 phase로 분리하고, 각 phase를 MLP로 hidden에 투영한 뒤
    interleave -> LIF membrane 누적 -> 3-step mean pooling -> RWKV -> LM head 순으로 처리한다.

    시간축 해석:
    LIF가 초성 -> 중성 -> 종성 순서로 membrane을 갱신한다.
    이전 phase와 이전 글자의 membrane 상태가 다음 입력에 영향을 주므로 문맥 연결이 생긴다.
    """
    def __init__(self, vocab_size, cho_dim, jung_dim, jong_dim,
                 cho_table, jung_table, jong_table):
        super().__init__()

        self.register_buffer('cho_table', cho_table)
        self.register_buffer('jung_table', jung_table)
        self.register_buffer('jong_table', jong_table)

        # phase별 비트 입력을 hidden으로 투영
        self.fc_cho = nn.Linear(cho_dim, HIDDEN)
        self.fc_jung = nn.Linear(jung_dim, HIDDEN)
        self.fc_jong = nn.Linear(jong_dim, HIDDEN)

        # LIF 이벤트 누적
        self.lif = snn.Leaky(beta=LIF_BETA)

        # pooled syllable state를 한 번 더 비선형 정리하는 local adaptor
        self.syllable_mixer = nn.Sequential(
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, HIDDEN * 2),
            SquaredReLU(),
            nn.Linear(HIDDEN * 2, HIDDEN),
        )

        # RWKV backbone
        self.blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])

        # LM head
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, char_ids, rwkv_states=None, return_state=False, profile_timing=False):
        B, S = char_ids.shape

        timings = None
        if profile_timing:
            timings = {}

            def sync_now():
                if char_ids.device.type == 'cuda':
                    torch.cuda.synchronize()

            sync_now()
            t_phase0 = time.perf_counter()

        # phase feature lookup (dense gather라 빠름)
        cho_feat = self.cho_table[char_ids]    # (B, S, cho_dim)
        jung_feat = self.jung_table[char_ids]  # (B, S, jung_dim)
        jong_feat = self.jong_table[char_ids]   # (B, S, jong_dim)

        # Project to hidden
        cho_h = self.fc_cho(cho_feat)    # (B, S, H)
        jung_h = self.fc_jung(jung_feat)  # (B, S, H)
        jong_h = self.fc_jong(jong_feat)   # (B, S, H)

        if profile_timing:
            sync_now()
            timings['phase_ms'] = (time.perf_counter() - t_phase0) * 1000.0
            t_lif0 = time.perf_counter()

        # Interleave: cho_0, jung_0, jong_0, cho_1, jung_1, jong_1, ...
        x = torch.stack([cho_h, jung_h, jong_h], dim=2)  # (B, S, 3, H)
        x = x.reshape(B, S * 3, HIDDEN)  # (B, S*3, H)

        # LIF sequential processing (시간축 이벤트 누적)
        mem = self.lif.init_leaky().to(device=x.device, dtype=x.dtype)
        mem_rec = torch.zeros(B, S * 3, HIDDEN, device=x.device, dtype=x.dtype)
        for t in range(S * 3):
            _, mem = self.lif(x[:, t], mem)
            mem_rec[:, t] = mem

        if profile_timing:
            sync_now()
            timings['lif_ms'] = (time.perf_counter() - t_lif0) * 1000.0
            t_pool0 = time.perf_counter()

        # 글자별 3-step mean pooling
        states = mem_rec.reshape(B, S, 3, HIDDEN).mean(dim=2)  # (B, S, H)
        states = states + 0.3 * self.syllable_mixer(states)

        if profile_timing:
            sync_now()
            timings['pool_ms'] = (time.perf_counter() - t_pool0) * 1000.0
            t_rwkv0 = time.perf_counter()

        # RWKV backbone with optional state passing
        if rwkv_states is None:
            rwkv_states = [None] * len(self.blocks)

        next_states = []
        for block, block_state in zip(self.blocks, rwkv_states):
            states, new_state = block(states, state=block_state, return_state=True)
            next_states.append(new_state)

        if profile_timing:
            sync_now()
            timings['rwkv_ms'] = (time.perf_counter() - t_rwkv0) * 1000.0
            t_head0 = time.perf_counter()

        logits = self.head(states)
        if profile_timing:
            sync_now()
            timings['head_ms'] = (time.perf_counter() - t_head0) * 1000.0
            timings['forward_ms'] = (
                timings['phase_ms']
                + timings['lif_ms']
                + timings['pool_ms']
                + timings['rwkv_ms']
                + timings['head_ms']
            )
        if return_state:
            if profile_timing:
                return logits, next_states, timings
            return logits, next_states
        if profile_timing:
            return logits, timings
        return logits


def unwrap_model(m):
    return m._orig_mod if hasattr(m, '_orig_mod') else m


def detach_rwkv_states(states):
    if states is None:
        return None
    detached = []
    for state in states:
        if state is None:
            detached.append(None)
        else:
            detached.append(tuple(s.detach() for s in state))
    return detached


# ============================================================
# [SECTION 6] LOSS
# ============================================================
def compute_hamming_penalty(logits, targets, hamming_matrix):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    probs = torch.softmax(flat_logits.float(), dim=-1)
    h_rows = hamming_matrix[flat_targets]
    return (probs * h_rows).sum(-1).mean()


# ============================================================
# [SECTION 7] DATA
# ============================================================
assert os.path.exists(CORPUS_PATH), f"Missing corpus file: {CORPUS_PATH}"

with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text = f.read(CORPUS_CHARS)

chars = sorted(set(text))
char2idx = {c: i + 1 for i, c in enumerate(chars)}
char2idx['<UNK>'] = 0
idx2char_global = {v: k for k, v in char2idx.items()}

# Phase tables
cho_table, jung_table, jong_table, cho_dim, jung_dim, jong_dim = build_phase_tables(char2idx)

# Text -> id array
text_ids_np = np.fromiter(
    (char2idx.get(c, 0) for c in text),
    dtype=np.int64,
    count=len(text)
)
split_char = int(len(text) * 0.9)
train_ids_np = text_ids_np[:split_char]
val_ids_np = text_ids_np[split_char:]


def build_stream_arrays(id_array, batch_size):
    usable_tokens = (len(id_array) // batch_size) * batch_size
    if usable_tokens < batch_size:
        raise ValueError('Not enough tokens to build contiguous streams.')
    streams = id_array[:usable_tokens].reshape(batch_size, -1)
    if streams.shape[1] <= SEQ_LEN:
        raise ValueError('Each stream must be longer than SEQ_LEN.')
    x = streams[:, :-1]
    y = streams[:, 1:]
    return x, y


train_stream_x, train_stream_y = build_stream_arrays(train_ids_np, BATCH_SIZE)
val_stream_x, val_stream_y = build_stream_arrays(val_ids_np, BATCH_SIZE)


def stream_positions(stream_x):
    width = stream_x.shape[1]
    return list(range(0, width - SEQ_LEN + 1, SEQ_LEN))


def stream_batch(stream_x, stream_y, pos):
    bi = stream_x[:, pos:pos + SEQ_LEN]
    bt = stream_y[:, pos:pos + SEQ_LEN]
    bi_t = torch.tensor(bi, device=DEVICE, dtype=torch.long)
    bt_t = torch.tensor(bt, device=DEVICE, dtype=torch.long)
    return bi_t, bt_t


train_positions = stream_positions(train_stream_x)
val_positions = stream_positions(val_stream_x)
MINI_VAL_CHUNKS = max(1, MINI_VAL_SAMPLES // BATCH_SIZE)

# Hamming matrix
hamming_matrix = build_hamming_matrix(char2idx).to(DEVICE)

print(f"📖 Corpus: {len(text):,} chars ({len(text)/1_000_000:.1f}M) | Vocab: {len(char2idx):,}")
print(f"📊 Train streams: {train_stream_x.shape[0]:,} x {train_stream_x.shape[1]:,} | Val streams: {val_stream_x.shape[0]:,} x {val_stream_x.shape[1]:,}")
print(f"📊 Train chunks/EP: {len(train_positions):,} | Val chunks: {len(val_positions):,}")


# ============================================================
# [SECTION 8] GENERATION TEST
# ============================================================
PROMPTS = [
    '봄비가 내리는 저녁,',
    '창문에 맺힌 물방울이',
    '서울의 새벽 지하철은',
    '너 없는 방 안에서',
]


@torch.no_grad()
def sample_from_logits(next_logits, temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    if temperature <= 0:
        return idx2char_global.get(int(torch.argmax(next_logits).item()), ' ')
    next_logits = next_logits / temperature
    k = min(top_k, next_logits.numel())
    vals, ids = torch.topk(next_logits, k)
    probs = torch.softmax(vals, dim=-1)
    chosen = ids[torch.multinomial(probs, 1)].item()
    return idx2char_global.get(chosen, ' ')


@torch.no_grad()
def prime_generation(prompt):
    prompt_ids = [char2idx.get(c, 0) for c in prompt]
    if not prompt_ids:
        return None, None

    rwkv_states = None
    last_logits = None
    model_ref = unwrap_model(model)

    for start in range(0, len(prompt_ids), SEQ_LEN):
        chunk = prompt_ids[start:start + SEQ_LEN]
        char_ids = torch.tensor([chunk], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, rwkv_states = model_ref(
                char_ids,
                rwkv_states=rwkv_states if STATE_PASSING else None,
                return_state=True,
            )
        if STATE_PASSING:
            rwkv_states = detach_rwkv_states(rwkv_states)

    return last_logits, rwkv_states


@torch.no_grad()
def generate_text(prompt, max_new=GEN_MAX_NEW_TOKENS,
                  temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    result = prompt
    model_ref = unwrap_model(model)
    last_logits, rwkv_states = prime_generation(prompt)

    if last_logits is None:
        seed_ids = torch.tensor([[char2idx.get(' ', 0)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, rwkv_states = model_ref(seed_ids, rwkv_states=None, return_state=True)

    for _ in range(max_new):
        next_char = sample_from_logits(
            last_logits[0, -1].float(),
            temperature=temperature,
            top_k=top_k,
        )
        result += next_char
        next_ids = torch.tensor([[char2idx.get(next_char, 0)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, rwkv_states = model_ref(
                next_ids,
                rwkv_states=rwkv_states if STATE_PASSING else None,
                return_state=True,
            )
        if STATE_PASSING:
            rwkv_states = detach_rwkv_states(rwkv_states)
    return result


def run_poetry_test(ep_num):
    unwrap_model(model).eval()
    print(f"\n{'='*60}")
    print(f"📝 EP {ep_num} — 시 생성 테스트 (GLIM v4.1 3-Phase + State Passing)")
    print(f"{'='*60}")
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] 프롬프트: {prompt}")
        print('-' * 40)
        print(generate_text(prompt))
    print(f"\n✅ EP {ep_num} 시 생성 완료!")


# ============================================================
# [SECTION 9] TRAINING
# ============================================================
def evaluate_stream(stream_x, stream_y, positions, max_chunks=None):
    total_loss = 0.0
    count = 0
    rwkv_states = None
    model_ref = unwrap_model(model)

    with torch.no_grad():
        for chunk_idx, pos in enumerate(positions):
            if max_chunks is not None and chunk_idx >= max_chunks:
                break
            bi_t, bt_t = stream_batch(stream_x, stream_y, pos)
            with autocast_ctx():
                logits, rwkv_states = model_ref(
                    bi_t,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True,
                )
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), bt_t.reshape(-1)
                )
            if STATE_PASSING:
                rwkv_states = detach_rwkv_states(rwkv_states)
            total_loss += loss.item()
            count += 1

    return total_loss / max(count, 1)


model = GLIM3PhaseLM(
    vocab_size=len(char2idx),
    cho_dim=cho_dim,
    jung_dim=jung_dim,
    jong_dim=jong_dim,
    cho_table=cho_table,
    jung_table=jung_table,
    jong_table=jong_table,
).to(DEVICE)

if USE_COMPILE and hasattr(torch, 'compile'):
    model = torch.compile(model)

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = len(train_positions)

total_params = sum(p.numel() for p in unwrap_model(model).parameters())
print(f"\n🚀 GLIM v4.3 — 3-Phase Event Encoder + RWKV + State Passing + Syllable Mixer")
print(f"   Params: {total_params:,}")
print(f"   SEQ_LEN: {SEQ_LEN} | LIF steps: {SEQ_LEN * 3} | State Passing: {STATE_PASSING}")
print(f"   BATCH: {BATCH_SIZE} | LR: {LR} | LAYERS: {N_LAYERS} | HIDDEN: {HIDDEN}")
print(f"   Batches/EP: {n_batches:,}")
print(f"   HAMMING_ALPHA: {HAMMING_ALPHA}")
print(f"   비교 기준: BPE baseline Val BPC 2.7596 (EP1, 50M)\n")

best_val = float('inf')

for ep in range(EPOCHS):
    model.train()
    total_ce = 0.0
    total_ham = 0.0
    count = 0
    rwkv_states = None

    for batch_idx, pos in enumerate(train_positions):
        t_start = time.time()
        bi_t, bt_t = stream_batch(train_stream_x, train_stream_y, pos)
        t_pack = (time.time() - t_start) * 1000

        t_compute_start = time.time()
        profile_this_step = PROFILE_TIMING and (batch_idx % LOG_EVERY == 0)
        with autocast_ctx():
            if profile_this_step:
                logits, next_states, timing_info = model(
                    bi_t,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True,
                    profile_timing=True,
                )
            else:
                logits, next_states = model(
                    bi_t,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True,
                )
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), bt_t.reshape(-1)
            )
            hamming_penalty = compute_hamming_penalty(logits, bt_t, hamming_matrix)
            loss = ce_loss + HAMMING_ALPHA * hamming_penalty

        opt.zero_grad(set_to_none=True)
        if USE_SCALER:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()

        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        t_compute = (time.time() - t_compute_start) * 1000
        if STATE_PASSING:
            rwkv_states = detach_rwkv_states(next_states)
        cur_batch_size = bi_t.size(0)
        smp_per_sec = int(cur_batch_size / ((t_pack + t_compute) / 1000)) if (t_pack + t_compute) > 0 else 0

        total_ce += ce_loss.item()
        total_ham += hamming_penalty.item()
        count += 1

        if batch_idx % LOG_EVERY == 0:
            msg = (
                f"EP {ep+1} | Batch {batch_idx}/{n_batches} | "
                f"CE: {ce_loss.item():.4f} | Ham: {hamming_penalty.item():.4f} | "
                f"PPL: {math.exp(min(ce_loss.item(), 20)):.2f} | "
                f"pack: {t_pack:.0f}ms | compute: {t_compute:.0f}ms | {smp_per_sec} smp/s"
            )
            if profile_this_step:
                msg += (
                    f" | phase: {timing_info['phase_ms']:.0f}ms"
                    f" | lif: {timing_info['lif_ms']:.0f}ms"
                    f" | pool: {timing_info['pool_ms']:.0f}ms"
                    f" | rwkv: {timing_info['rwkv_ms']:.0f}ms"
                    f" | head: {timing_info['head_ms']:.0f}ms"
                )
            print(msg)

        if batch_idx > 0 and batch_idx % MINI_VAL_EVERY == 0:
            model.eval()
            mini_ce = evaluate_stream(
                val_stream_x,
                val_stream_y,
                val_positions,
                max_chunks=MINI_VAL_CHUNKS,
            )
            mini_bpc = mini_ce / math.log(2)
            print(
                f"[MiniVal] EP {ep+1} | Batch {batch_idx} | "
                f"BPC: {mini_bpc:.4f} | PPL: {math.exp(min(mini_ce, 20)):.2f}"
            )
            model.train()

    avg_train_ce = total_ce / count
    avg_train_ham = total_ham / count

    model.eval()
    avg_val_ce = evaluate_stream(val_stream_x, val_stream_y, val_positions)
    val_bpc = avg_val_ce / math.log(2)

    print(
        f"✅ EP {ep+1} | Train CE: {avg_train_ce:.4f} | Ham: {avg_train_ham:.4f} | "
        f"Val CE: {avg_val_ce:.4f} | Val PPL: {math.exp(min(avg_val_ce, 20)):.2f} | "
        f"Val BPC: {val_bpc:.4f}"
    )

    ckpt_data = {
        'model_state': unwrap_model(model).state_dict(),
        'char2idx': char2idx,
        'config': {
            'version': 'v4.3_3phase_statepass_syllable_mixer',
            'seq_len': SEQ_LEN,
            'hidden': HIDDEN,
            'n_layers': N_LAYERS,
            'lif_beta': LIF_BETA,
            'cho_dim': cho_dim,
            'jung_dim': jung_dim,
            'jong_dim': jong_dim,
            'state_passing': STATE_PASSING,
        }
    }
    torch.save(ckpt_data, LATEST_SAVE_PATH)
    print(f"💾 EP {ep+1} checkpoint saved! ({LATEST_SAVE_PATH})")

    if avg_val_ce < best_val:
        best_val = avg_val_ce
        torch.save(ckpt_data, SAVE_PATH)
        print(f"💾 Best model saved! (Val CE: {best_val:.4f})")

    run_poetry_test(ep + 1)
    model.train()

best_bpc = best_val / math.log(2)
print(f"\n{'='*60}")
print('🏆 GLIM v4.3 3-Phase 완료!')
print(f"   Best Val CE: {best_val:.4f} | Best Val BPC: {best_bpc:.4f}")
print('   ────────────────────────────────')
print('   BPE baseline:  Val BPC 2.7596')
print('   GLIM v3.0:     Val BPC 3.2375')
print(f"   GLIM v4.3:     Val BPC {best_bpc:.4f}")
print(f"{'='*60}")
