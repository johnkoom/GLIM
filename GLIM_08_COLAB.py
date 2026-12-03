# ============================================================
# GLIM v8.0 — v3 + v7 합체: FiLM 구조 주입 + Semantic Commit
# ============================================================
#
# v3.0 장점: FiLM + Aux → 어휘 자연스러움, 구조 활용
# v7.0 장점: Semantic Commit Gate → 문맥 유지력, 의미 흐름
#
# v8.0 = 둘 다:
# - FiLM Conditioning: 가획/구조 피처로 hidden state 변조 (v3에서)
# - Structure Aux Loss: hidden에서 초/중/종/방향 복원 강제 (v3에서)
# - Semantic Commit Gate: 경계에서 w→s 커밋 (v7에서)
# - RWKV 입력 = x + Ww*w + Ws*s (v7에서)
# - 경계 강도 등급 (v7에서)
# - 의미 이해 지표: 주제일관성 + 프롬프트관련성 (신규)
#
# 파이프라인:
# 글자 → 3-Phase LIF → LearnedPhasePooling
# → ★ FiLM 구조 변조 (gamma*x + beta)
# → Mamba (lexical accumulator)
# → SemanticCommitGate (w→s 커밋)
# → RWKV (x + Ww*w + Ws*s)
# → LM head + Aux heads

import gc
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()
    print(f"🧹 GPU 메모리 정리 완료. 현재 사용: {torch.cuda.memory_allocated()/1e9:.2f} GB")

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


# ============================================================
# [SECTION 0] 설정
# ============================================================
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'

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
BATCH_SIZE = 256
EPOCHS = 1
LR = 8e-4
HIDDEN = 512
LIF_BETA = 0.85
CORPUS_CHARS = 50_000_000
HAMMING_ALPHA = 0.1
AUX_ALPHA_START = 0.10   # 초반: 구조 학습 강하게
AUX_ALPHA_END = 0.02     # 후반: LM 최적화에 집중
# aux_alpha는 학습 진행에 따라 선형 decay

N_MAMBA_LAYERS = 2
N_RWKV_LAYERS = 4
D_STATE = 16
D_CONV = 4
EXPAND = 1

# 가획 구조 피처 (v3에서 가져옴)
GAHWOEK_PLUS_DIM = 8  # [cho_group, cho_level, cho_double, jong_present, jong_group, jong_level, jong_compound, jong_parts]

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 8192
MAX_GRAD_NORM = 1.0
USE_COMPILE = False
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
    'ㅏ': '10', 'ㅐ': '1010', 'ㅑ': '1010', 'ㅒ': '101010',
    'ㅓ': '01', 'ㅔ': '0110', 'ㅕ': '0101', 'ㅖ': '010110',
    'ㅗ': '110', 'ㅘ': '11010', 'ㅙ': '1101010', 'ㅚ': '11011',
    'ㅛ': '110110', 'ㅜ': '011', 'ㅝ': '01101', 'ㅞ': '011010',
    'ㅟ': '0111', 'ㅠ': '011011', 'ㅡ': '00', 'ㅢ': '001', 'ㅣ': '1'
}

COMPOUND_JONG_PARTS = {
    'ㄳ': ('ㄱ', 'ㅅ'), 'ㄵ': ('ㄴ', 'ㅈ'), 'ㄶ': ('ㄴ', 'ㅎ'),
    'ㄺ': ('ㄹ', 'ㄱ'), 'ㄻ': ('ㄹ', 'ㅁ'), 'ㄼ': ('ㄹ', 'ㅂ'),
    'ㄽ': ('ㄹ', 'ㅅ'), 'ㄾ': ('ㄹ', 'ㅌ'), 'ㄿ': ('ㄹ', 'ㅍ'),
    'ㅀ': ('ㄹ', 'ㅎ'), 'ㅄ': ('ㅂ', 'ㅅ'),
}

GAHWOEK = {
    'ㄱ': (0, 0), 'ㅋ': (0, 1), 'ㄲ': (0, 2),
    'ㄴ': (1, 0), 'ㄷ': (1, 1), 'ㅌ': (1, 2), 'ㄸ': (1, 3),
    'ㅁ': (2, 0), 'ㅂ': (2, 1), 'ㅍ': (2, 2), 'ㅃ': (2, 3),
    'ㅅ': (3, 0), 'ㅈ': (3, 1), 'ㅊ': (3, 2), 'ㅉ': (3, 3), 'ㅆ': (3, 4),
    'ㅇ': (4, 0), 'ㅎ': (4, 1),
    'ㄹ': (5, 0),
}
DOUBLE_CHO = {'ㄲ', 'ㄸ', 'ㅃ', 'ㅆ', 'ㅉ'}
CHO_TO_INDEX = {j: i for i, j in enumerate(CHOSUNG_LIST)}
JUNG_TO_INDEX = {j: i for i, j in enumerate(JUNGSUNG_LIST)}
JONG_TO_INDEX = {j: i for i, j in enumerate(JONGSUNG_LIST)}


def decompose_syllable(char):
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    return CHOSUNG_LIST[code // (21 * 28)], JUNGSUNG_LIST[(code % (21 * 28)) // 28], JONGSUNG_LIST[code % 28]


def char_to_glim_bits(char):
    if '\uAC00' <= char <= '\uD7A3':
        code = ord(char) - 0xAC00
        cho_idx = code // (21 * 28)
        jung_idx = (code % (21 * 28)) // 28
        jong_idx = code % 28
        bits = CONSONANT_BITS.get(CHOSUNG_LIST[cho_idx], '')
        bits += VOWEL_BITS.get(JUNGSUNG_LIST[jung_idx], '')
        if jong_idx > 0:
            bits += CONSONANT_BITS.get(JONGSUNG_LIST[jong_idx], '')
        return bits
    return ''


def has_jongsung(char):
    if '\uAC00' <= char <= '\uD7A3':
        return (ord(char) - 0xAC00) % 28 != 0
    return False


# ============================================================
# [SECTION 2A] PHASE TABLES (v7 방식)
# ============================================================
def build_phase_tables(char2idx):
    V = len(char2idx)
    max_cho = max(len(CONSONANT_BITS.get(c, '')) for c in CHOSUNG_LIST)
    max_jung = max(len(VOWEL_BITS.get(v, '')) for v in JUNGSUNG_LIST)
    max_jung_dir = 2
    max_jong = max(len(CONSONANT_BITS.get(c, '')) for c in JONGSUNG_LIST if c) + 1

    cho_dim = max_cho + 1
    jung_dim = max_jung + max_jung_dir
    jong_dim = max_jong

    cho_table = torch.zeros(V, cho_dim, dtype=torch.float32)
    jung_table = torch.zeros(V, jung_dim, dtype=torch.float32)
    jong_table = torch.zeros(V, jong_dim, dtype=torch.float32)

    for char, idx in char2idx.items():
        if '\uAC00' <= char <= '\uD7A3':
            code = ord(char) - 0xAC00
            cho_idx = code // (21 * 28)
            jung_idx = (code % (21 * 28)) // 28
            jong_idx = code % 28

            cho = CHOSUNG_LIST[cho_idx]
            cho_bits = CONSONANT_BITS.get(cho, '')
            for j, b in enumerate(cho_bits):
                cho_table[idx, j] = float(b)
            jung = JUNGSUNG_LIST[jung_idx]
            jung_bits = VOWEL_BITS.get(jung, '')
            for j, b in enumerate(jung_bits):
                jung_table[idx, j] = float(b)
            d = 1.0 if jung in ('ㅏ','ㅐ','ㅑ','ㅒ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅣ') else -1.0
            jung_table[idx, max_jung] = d
            d2 = 1.0 if jung in ('ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ') else -1.0
            jung_table[idx, max_jung + 1] = d2
            if jong_idx > 0:
                jong_table[idx, 0] = 1.0
                jong = JONGSUNG_LIST[jong_idx]
                jong_bits = CONSONANT_BITS.get(jong, '')
                for j, b in enumerate(jong_bits):
                    jong_table[idx, j + 1] = float(b)
        elif char not in ('<UNK>',):
            cho_table[idx, max_cho] = 1.0
            for bit in range(min(len(char.encode('utf-8')) * 8, max_cho)):
                byte_val = char.encode('utf-8')[bit // 8]
                if (byte_val >> (7 - bit % 8)) & 1:
                    cho_table[idx, bit] = 1.0

    print(f"🧱 3-Phase tables built! V={V}, cho={cho_dim}, jung={jung_dim}, jong={jong_dim}")
    return cho_table, jung_table, jong_table, cho_dim, jung_dim, jong_dim


# ============================================================
# [SECTION 2B] 가획 구조 피처 (v3에서 가져옴) — FiLM용
# ============================================================
def _encode_gahwoek_jong(jong):
    if not jong:
        return 0.0, 0.0, 0.0, 0.0
    if jong in GAHWOEK:
        g, l = GAHWOEK[jong]
        return g / 5.0, l / 4.0, 0.0, 0.5
    if jong in COMPOUND_JONG_PARTS:
        parts = COMPOUND_JONG_PARTS[jong]
        g_vals, l_vals = [], []
        for part in parts:
            if part in GAHWOEK:
                g, l = GAHWOEK[part]
                g_vals.append(g / 5.0)
                l_vals.append(l / 4.0)
        if g_vals:
            return sum(g_vals)/len(g_vals), sum(l_vals)/len(l_vals), 1.0, len(parts)/2.0
        return 0.0, 0.0, 1.0, len(parts) / 2.0
    return 0.0, 0.0, 0.0, 1.0


def build_gahwoek_plus_features(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    feat = torch.zeros(V, GAHWOEK_PLUS_DIM, dtype=torch.float32)
    for idx in range(V):
        char = idx2char.get(idx, '')
        if not (len(char) == 1 and '\uAC00' <= char <= '\uD7A3'):
            continue
        result = decompose_syllable(char)
        if not result:
            continue
        cho, jung, jong = result
        if cho in GAHWOEK:
            g, l = GAHWOEK[cho]
            feat[idx, 0] = g / 5.0
            feat[idx, 1] = l / 4.0
        feat[idx, 2] = 1.0 if cho in DOUBLE_CHO else 0.0
        if jong:
            feat[idx, 3] = 1.0
            jg, jl, is_compound, parts_count = _encode_gahwoek_jong(jong)
            feat[idx, 4] = jg
            feat[idx, 5] = jl
            feat[idx, 6] = is_compound
            feat[idx, 7] = parts_count
    print(f"🧬 가획+ 구조 피처 built! V={V}, dim={GAHWOEK_PLUS_DIM}")
    return feat


# ============================================================
# [SECTION 2C] Structure Aux Label Tables (v3에서 가져옴)
# ============================================================
N_CHO_AUX = 1 + len(CHOSUNG_LIST)    # 0=OTHER, 1..19
N_JUNG_AUX = 1 + len(JUNGSUNG_LIST)  # 0=OTHER, 1..21
N_JONG_AUX = 2 + (len(JONGSUNG_LIST) - 1)  # 0=OTHER, 1=NONE, 2..28
N_DIR_AUX = 4  # [UP, DOWN, LEFT, RIGHT]


def direction_multilabel(jung):
    up    = 1.0 if jung in {'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ'} else 0.0
    down  = 1.0 if jung in {'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ'} else 0.0
    left  = 1.0 if jung in {'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅝ', 'ㅞ'} else 0.0
    right = 1.0 if jung in {'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅘ', 'ㅙ'} else 0.0
    return [up, down, left, right]


def build_structure_label_tables(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    cho_tbl = torch.zeros(V, dtype=torch.long)
    jung_tbl = torch.zeros(V, dtype=torch.long)
    jong_tbl = torch.zeros(V, dtype=torch.long)
    dir_tbl = torch.zeros(V, N_DIR_AUX, dtype=torch.float32)
    compound_tbl = torch.zeros(V, dtype=torch.float32)

    for idx in range(V):
        char = idx2char.get(idx, '')
        if not (len(char) == 1 and '\uAC00' <= char <= '\uD7A3'):
            continue
        result = decompose_syllable(char)
        if not result:
            continue
        cho, jung, jong = result
        cho_tbl[idx] = CHO_TO_INDEX[cho] + 1
        jung_tbl[idx] = JUNG_TO_INDEX[jung] + 1
        dir_tbl[idx] = torch.tensor(direction_multilabel(jung), dtype=torch.float32)
        if jong:
            jong_tbl[idx] = JONG_TO_INDEX[jong] + 1
            if jong in COMPOUND_JONG_PARTS:
                compound_tbl[idx] = 1.0
        else:
            jong_tbl[idx] = 1
    print("🧱 Structure Aux label tables built!")
    return cho_tbl, jung_tbl, jong_tbl, dir_tbl, compound_tbl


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
# [SECTION 4A] MAMBA — lexical accumulator (v7 유지)
# ============================================================
class SelectiveSSM(nn.Module):
    def __init__(self, d_inner, d_state=16):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A.clone()))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.dt_proj = nn.Linear(d_inner, d_inner, bias=True)
        self.B_proj = nn.Linear(d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(d_inner, d_state, bias=False)
        with torch.no_grad():
            dt_init = torch.exp(torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.dt_proj.bias.copy_(torch.log(torch.exp(dt_init) - 1.0))

    def forward(self, x, h_prev=None):
        batch, seq_len, d = x.shape
        dt = F.softplus(self.dt_proj(x))
        B_seq = self.B_proj(x)
        C_seq = self.C_proj(x)
        A = -torch.exp(self.A_log)
        h = h_prev if h_prev is not None else torch.zeros(batch, d, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seq_len):
            dt_t = dt[:, t].unsqueeze(-1)
            h = torch.exp(dt_t * A) * h + dt_t * B_seq[:, t].unsqueeze(-2) * x[:, t].unsqueeze(-1)
            ys.append(torch.sum(h * C_seq[:, t].unsqueeze(-2), dim=-1))
        y = torch.stack(ys, dim=1)
        return y + self.D.unsqueeze(0).unsqueeze(0) * x, h


class MambaBlock(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.d_conv = d_conv
        d_inner = dim * expand
        self.d_inner = d_inner
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, padding=0, groups=d_inner, bias=True)
        self.ssm = SelectiveSSM(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, state=None, return_state=False):
        residual = x
        x = self.norm(x)
        xz = self.in_proj(x)
        x_ssm, z = xz.chunk(2, dim=-1)
        x_t = x_ssm.transpose(1, 2)
        conv_cache = state[0] if state is not None else None
        ssm_h = state[1] if state is not None else None
        if conv_cache is not None:
            x_t = torch.cat([conv_cache, x_t], dim=2)
        else:
            x_t = torch.cat([torch.zeros(x_t.shape[0], x_t.shape[1], self.d_conv-1, device=x_t.device, dtype=x_t.dtype), x_t], dim=2)
        new_conv_cache = x_t[:, :, -(self.d_conv - 1):].detach()
        x_conv = F.silu(self.conv1d(x_t).transpose(1, 2))
        y, h_last = self.ssm(x_conv, h_prev=ssm_h)
        y = self.out_proj(self.dropout(y * F.silu(z)))
        out = residual + y
        if return_state:
            return out, (new_conv_cache, h_last)
        return out


# ============================================================
# [SECTION 4B] RWKV (v7 유지)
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
        mr, mk, mv = torch.sigmoid(self.mu_r), torch.sigmoid(self.mu_k), torch.sigmoid(self.mu_v)
        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * xp))
        k = self.W_k(mk * x + (1 - mk) * xp)
        v = self.W_v(mv * x + (1 - mv) * xp)
        out = torch.zeros_like(x)
        w_decay = torch.exp(torch.clamp(self.w, max=0.0)).to(dtype=x.dtype)
        for t in range(T):
            wk = torch.exp(torch.clamp(self.w + k[:, t], max=30.0)).to(dtype=x.dtype)
            out[:, t] = (a + wk * v[:, t]) / (b + wk + 1e-8)
            a = w_decay * a + wk * v[:, t]
            b = w_decay * b + wk
        out = self.W_o(r * out)
        if return_state:
            return out, (x[:, -1], a, b)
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
        self.cm = nn.Sequential(nn.Linear(dim, dim * 4), SquaredReLU(), nn.Linear(dim * 4, dim))

    def forward(self, x, state=None, return_state=False):
        tm_out, new_state = self.tm(self.ln1(x), state=state, return_state=True)
        x = x + tm_out
        x = x + self.cm(self.ln2(x))
        if return_state:
            return x, new_state
        return x


# ============================================================
# [SECTION 4C] LEARNED PHASE POOLING (v7 유지)
# ============================================================
class LearnedPhasePooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim * 3, dim)
        self.ln = nn.LayerNorm(dim)

    def forward(self, phases):
        B, S, _, H = phases.shape
        return self.ln(self.proj(phases.reshape(B, S, 3 * H)))


# ============================================================
# [SECTION 4D] ★ FiLM CONDITIONING — v3에서 가져옴
# ============================================================
class FiLMConditioner(nn.Module):
    """가획 구조 피처로 hidden state를 변조.
    states = states * (1 + scale * tanh(gamma)) + scale * beta
    구조 정보가 모든 위치에서 표현을 직접 스케일링+시프트.
    """
    def __init__(self, dim, feat_dim):
        super().__init__()
        self.film_proj = nn.Linear(feat_dim, dim * 2)
        self.film_scale = nn.Parameter(torch.tensor(0.10))

    def forward(self, states, feat):
        gamma, beta = self.film_proj(feat).chunk(2, dim=-1)
        scale = torch.tanh(self.film_scale)
        return states * (1.0 + scale * torch.tanh(gamma)) + scale * beta


# ============================================================
# [SECTION 4E] SEMANTIC COMMIT GATE (v7 유지)
# ============================================================
class SemanticCommitGate(nn.Module):
    def __init__(self, dim, vocab_size, char2idx):
        super().__init__()
        self.boundary_detect = nn.Sequential(nn.Linear(dim, dim // 4), nn.SiLU(), nn.Linear(dim // 4, 1))
        self.lex_gate = nn.Linear(dim * 2, dim)
        self.lex_proj = nn.Linear(dim, dim)
        self.commit_proj = nn.Linear(dim, dim)
        self.commit_gate = nn.Linear(dim * 2, dim)
        self.Ww = nn.Linear(dim, dim, bias=False)
        self.Ws = nn.Linear(dim, dim, bias=False)
        self.ln = nn.LayerNorm(dim)
        # ★ commit 기여분 스케일: 작게 시작 → v3 backbone 주도권 유지
        self.commit_scale = nn.Parameter(torch.tensor(0.1))
        self.flush_logit = nn.Parameter(torch.tensor(0.0))
        self.boundary_bias = nn.Parameter(torch.tensor([0.0, 0.6, 1.0, 1.6]))

        _idx2char = {v: k for k, v in char2idx.items()}
        _weak = {' '}
        _medium = {',', ':', ';'}
        _strong = {'.', '!', '?', '\n'}
        grade_lookup = torch.zeros(vocab_size, dtype=torch.long)
        for idx in range(vocab_size):
            c = _idx2char.get(idx, '')
            if c in _strong: grade_lookup[idx] = 3
            elif c in _medium: grade_lookup[idx] = 2
            elif c in _weak: grade_lookup[idx] = 1
        self.register_buffer('grade_lookup', grade_lookup)

    def forward(self, x, char_ids=None, w_prev=None, s_prev=None, last_was_boundary=None):
        B, S, H = x.shape
        bd_logits = self.boundary_detect(x).squeeze(-1)
        if char_ids is not None:
            grades = self.grade_lookup[char_ids]
            bias_per_pos = self.boundary_bias[grades]
            shifted_bias = torch.zeros_like(bias_per_pos)
            shifted_bias[:, 1:] = bias_per_pos[:, :-1]
            if last_was_boundary is not None:
                shifted_bias[:, 0:1] = last_was_boundary
            bd_logits = bd_logits + shifted_bias
        bd = torch.sigmoid(bd_logits).unsqueeze(-1)
        flush_alpha = torch.sigmoid(self.flush_logit)

        w = w_prev if w_prev is not None else torch.zeros(B, H, device=x.device, dtype=x.dtype)
        s = s_prev if s_prev is not None else torch.zeros(B, H, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(S):
            xt, bt = x[:, t], bd[:, t]
            lg = torch.sigmoid(self.lex_gate(torch.cat([w, xt], dim=-1)))
            w = lg * self.lex_proj(xt) + (1 - lg) * w
            cc = self.commit_proj(w)
            cg = torch.sigmoid(self.commit_gate(torch.cat([s, cc], dim=-1)))
            s = (1 - bt * cg) * s + bt * cg * cc
            w = (1 - bt * flush_alpha) * w
            # commit은 약한 잔차 보조 (v3 backbone 주도권 유지)
            cs = torch.tanh(self.commit_scale)
            outs.append(xt + cs * (self.Ww(w) + self.Ws(s)))

        last_bd_grade = None
        if char_ids is not None:
            last_bd_grade = self.boundary_bias[self.grade_lookup[char_ids[:, -1:]]]
        return self.ln(torch.stack(outs, dim=1)), w, s, last_bd_grade


# ============================================================
# [SECTION 5] v8.0 모델
# ============================================================
class GLIMv8LM(nn.Module):
    """GLIM v8.0: FiLM 구조 주입 + Semantic Commit.

    파이프라인:
    글자 → 3-Phase LIF → LearnedPhasePooling
    → ★ FiLM (가획 구조 변조)
    → Mamba (lexical accumulator)
    → SemanticCommitGate (w→s 커밋)
    → RWKV (x + Ww*w + Ws*s)
    → LM head + Aux heads (초/중/종/방향/겹받침)
    """
    def __init__(self, vocab_size, cho_dim, jung_dim, jong_dim,
                 cho_table, jung_table, jong_table,
                 gahwoek_plus_feat, char2idx,
                 aux_cho_tbl, aux_jung_tbl, aux_jong_tbl, aux_dir_tbl, aux_compound_tbl):
        super().__init__()

        self.register_buffer('cho_table', cho_table)
        self.register_buffer('jung_table', jung_table)
        self.register_buffer('jong_table', jong_table)
        self.register_buffer('gahwoek_plus_feat', gahwoek_plus_feat)

        # Aux label buffers
        self.register_buffer('aux_cho_tbl', aux_cho_tbl)
        self.register_buffer('aux_jung_tbl', aux_jung_tbl)
        self.register_buffer('aux_jong_tbl', aux_jong_tbl)
        self.register_buffer('aux_dir_tbl', aux_dir_tbl)
        self.register_buffer('aux_compound_tbl', aux_compound_tbl)

        self.fc_cho = nn.Linear(cho_dim, HIDDEN)
        self.fc_jung = nn.Linear(jung_dim, HIDDEN)
        self.fc_jong = nn.Linear(jong_dim, HIDDEN)

        self.lif = snn.Leaky(beta=LIF_BETA)
        self.phase_pool = LearnedPhasePooling(HIDDEN)

        # ★ FiLM (v3에서)
        self.film = FiLMConditioner(HIDDEN, GAHWOEK_PLUS_DIM)

        # Mamba
        self.mamba_blocks = nn.ModuleList([
            MambaBlock(HIDDEN, d_state=D_STATE, d_conv=D_CONV, expand=EXPAND, dropout=0.1)
            for _ in range(N_MAMBA_LAYERS)
        ])

        # Semantic Commit Gate (v7에서)
        self.commit_gate = SemanticCommitGate(HIDDEN, vocab_size, char2idx)

        # RWKV
        self.rwkv_blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_RWKV_LAYERS)])

        # LM head
        self.head = nn.Linear(HIDDEN, vocab_size)

        # ★ Aux heads (v3에서)
        self.aux_cho = nn.Linear(HIDDEN, N_CHO_AUX)
        self.aux_jung = nn.Linear(HIDDEN, N_JUNG_AUX)
        self.aux_jong = nn.Linear(HIDDEN, N_JONG_AUX)
        self.aux_dir = nn.Linear(HIDDEN, N_DIR_AUX)
        self.aux_compound = nn.Linear(HIDDEN, 1)

    def forward(self, char_ids, mamba_states=None, commit_state=None,
                rwkv_states=None, return_state=False, return_aux=False,
                profile_timing=False):
        B, S = char_ids.shape
        timings = None
        if profile_timing:
            timings = {}
            def sync_now():
                if char_ids.device.type == 'cuda': torch.cuda.synchronize()
            sync_now()
            t0 = time.perf_counter()

        # Phase encoding + LIF
        cho_h = self.fc_cho(self.cho_table[char_ids])
        jung_h = self.fc_jung(self.jung_table[char_ids])
        jong_h = self.fc_jong(self.jong_table[char_ids])

        x = torch.stack([cho_h, jung_h, jong_h], dim=2).reshape(B, S * 3, HIDDEN)
        mem = self.lif.init_leaky().to(device=x.device, dtype=x.dtype)
        mem_rec = torch.zeros(B, S * 3, HIDDEN, device=x.device, dtype=x.dtype)
        for t in range(S * 3):
            _, mem = self.lif(x[:, t], mem)
            mem_rec[:, t] = mem

        phases = mem_rec.reshape(B, S, 3, HIDDEN)
        states = self.phase_pool(phases)

        # ★ FiLM 구조 변조
        gf_plus = self.gahwoek_plus_feat[char_ids]
        states = self.film(states, gf_plus)

        if profile_timing:
            sync_now()
            timings['phase_ms'] = (time.perf_counter() - t0) * 1000.0
            t_mamba0 = time.perf_counter()

        # Mamba
        if mamba_states is None:
            mamba_states = [None] * N_MAMBA_LAYERS
        next_mamba_states = []
        for block, ms in zip(self.mamba_blocks, mamba_states):
            states, block_state = block(states, state=ms, return_state=True)
            next_mamba_states.append(block_state)

        if profile_timing:
            sync_now()
            timings['mamba_ms'] = (time.perf_counter() - t_mamba0) * 1000.0
            t_commit0 = time.perf_counter()

        # Semantic Commit Gate
        w_prev = commit_state[0] if commit_state is not None else None
        s_prev = commit_state[1] if commit_state is not None else None
        last_bd = commit_state[2] if commit_state is not None else None
        states, w_last, s_last, last_bd_out = self.commit_gate(
            states, char_ids=char_ids, w_prev=w_prev, s_prev=s_prev, last_was_boundary=last_bd)
        new_commit_state = (w_last, s_last, last_bd_out)

        if profile_timing:
            sync_now()
            timings['commit_ms'] = (time.perf_counter() - t_commit0) * 1000.0
            t_rwkv0 = time.perf_counter()

        # RWKV
        if rwkv_states is None:
            rwkv_states = [None] * N_RWKV_LAYERS
        next_rwkv_states = []
        for block, rs in zip(self.rwkv_blocks, rwkv_states):
            states, new_state = block(states, state=rs, return_state=True)
            next_rwkv_states.append(new_state)

        if profile_timing:
            sync_now()
            timings['rwkv_ms'] = (time.perf_counter() - t_rwkv0) * 1000.0
            t_head0 = time.perf_counter()

        logits = self.head(states)

        if profile_timing:
            sync_now()
            timings['head_ms'] = (time.perf_counter() - t_head0) * 1000.0
            timings['forward_ms'] = sum(timings.values())

        # Aux outputs
        aux = None
        if return_aux:
            aux = {
                'cho': self.aux_cho(states),
                'jung': self.aux_jung(states),
                'jong': self.aux_jong(states),
                'dir': self.aux_dir(states),
                'compound': self.aux_compound(states).squeeze(-1),
            }

        if return_state:
            result = (logits, next_mamba_states, new_commit_state, next_rwkv_states)
            if return_aux: result = result + (aux,)
            if profile_timing: result = result + (timings,)
            return result
        return logits


def unwrap_model(m):
    return m._orig_mod if hasattr(m, '_orig_mod') else m


def detach_mamba_states(states):
    if states is None: return None
    out = []
    for s in states:
        if s is None: out.append(None)
        else: out.append((s[0].detach(), s[1].detach()))
    return out


def detach_commit_state(state):
    if state is None: return None
    w, s, last_bd = state
    return (w.detach(), s.detach(), last_bd.detach() if last_bd is not None else None)


def detach_rwkv_states(states):
    if states is None: return None
    return [tuple(s.detach() for s in st) if st is not None else None for st in states]


# ============================================================
# [SECTION 6] LOSS
# ============================================================
def compute_hamming_penalty(logits, targets, hamming_matrix):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    probs = torch.softmax(flat_logits.float(), dim=-1)
    return (probs * hamming_matrix[flat_targets]).sum(-1).mean()


def compute_aux_loss(aux, char_ids, model_ref):
    """Structure Aux Loss: hidden state에서 초/중/종/방향/겹받침 복원."""
    cho_labels = model_ref.aux_cho_tbl[char_ids]
    jung_labels = model_ref.aux_jung_tbl[char_ids]
    jong_labels = model_ref.aux_jong_tbl[char_ids]
    dir_labels = model_ref.aux_dir_tbl[char_ids]
    compound_labels = model_ref.aux_compound_tbl[char_ids]

    loss_cho = F.cross_entropy(aux['cho'].reshape(-1, N_CHO_AUX), cho_labels.reshape(-1))
    loss_jung = F.cross_entropy(aux['jung'].reshape(-1, N_JUNG_AUX), jung_labels.reshape(-1))
    loss_jong = F.cross_entropy(aux['jong'].reshape(-1, N_JONG_AUX), jong_labels.reshape(-1))
    loss_dir = F.binary_cross_entropy_with_logits(aux['dir'], dir_labels)
    loss_compound = F.binary_cross_entropy_with_logits(aux['compound'], compound_labels)

    return (loss_cho + loss_jung + loss_jong + loss_dir + loss_compound) / 5.0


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

cho_table, jung_table, jong_table, cho_dim, jung_dim, jong_dim = build_phase_tables(char2idx)
gahwoek_plus_feat = build_gahwoek_plus_features(char2idx)
aux_cho_tbl, aux_jung_tbl, aux_jong_tbl, aux_dir_tbl, aux_compound_tbl = build_structure_label_tables(char2idx)

text_ids_np = np.fromiter((char2idx.get(c, 0) for c in text), dtype=np.int64, count=len(text))
split_char = int(len(text) * 0.9)
train_ids_np = text_ids_np[:split_char]
val_ids_np = text_ids_np[split_char:]


def build_stream_arrays(id_array, batch_size):
    usable = (len(id_array) // batch_size) * batch_size
    streams = id_array[:usable].reshape(batch_size, -1)
    return streams[:, :-1], streams[:, 1:]


train_stream_x, train_stream_y = build_stream_arrays(train_ids_np, BATCH_SIZE)
val_stream_x, val_stream_y = build_stream_arrays(val_ids_np, BATCH_SIZE)


def stream_positions(stream_x):
    return list(range(0, stream_x.shape[1] - SEQ_LEN + 1, SEQ_LEN))


def stream_batch(stream_x, stream_y, pos):
    bi = torch.tensor(stream_x[:, pos:pos+SEQ_LEN], device=DEVICE, dtype=torch.long)
    bt = torch.tensor(stream_y[:, pos:pos+SEQ_LEN], device=DEVICE, dtype=torch.long)
    return bi, bt


train_positions = stream_positions(train_stream_x)
val_positions = stream_positions(val_stream_x)
MINI_VAL_CHUNKS = max(1, MINI_VAL_SAMPLES // BATCH_SIZE)

hamming_matrix = build_hamming_matrix(char2idx).to(DEVICE)

print("📚 어절 사전 구축 중...")
_eojeol_set = set(text.split())
print(f"📚 어절 사전: {len(_eojeol_set):,}개")
print(f"📖 Corpus: {len(text):,} chars ({len(text)/1e6:.1f}M) | Vocab: {len(char2idx):,}")
print(f"📊 Train: {train_stream_x.shape[0]:,} x {train_stream_x.shape[1]:,} | Val: {val_stream_x.shape[0]:,} x {val_stream_x.shape[1]:,}")
print(f"📊 Train chunks/EP: {len(train_positions):,} | Val chunks: {len(val_positions):,}")

_corpus_text = text  # novelty 측정용 보존
del text_ids_np, train_ids_np, val_ids_np
gc.collect()


# ============================================================
# [SECTION 8] 한국어 품질 + ★ 의미 이해 지표
# ============================================================
_BATCHIM_JOSA = {'이', '을', '은'}
_NO_BATCHIM_JOSA = {'가', '를', '는'}


def extract_content_words(text_str):
    """2글자 이상 한글 어절 추출 (조사 제거 안 함, 대략적 내용어)"""
    eojeols = text_str.split()
    return [e for e in eojeols if len(e) >= 2 and any('\uAC00' <= c <= '\uD7A3' for c in e)]


def measure_novelty(gen_text, corpus, sample_step=3):
    """생성문이 코퍼스에서 연속으로 몇 글자까지 일치하는지 측정.
    max_match: 최대 연속 일치 길이 (길수록 암기)
    avg_match: 평균 연속 일치 길이
    novelty_ratio: 코퍼스에 5글자 이상 연속 안 나오는 비율 (높을수록 창작)
    """
    if len(gen_text) < 5 or len(corpus) < 5:
        return {'max_match': 0, 'avg_match': 0.0, 'novelty_ratio': 1.0}
    matches = []
    for i in range(0, len(gen_text) - 4, sample_step):
        best = 0
        for length in range(5, min(30, len(gen_text) - i) + 1):
            if gen_text[i:i+length] in corpus:
                best = length
            else:
                break
        matches.append(best)
    max_m = max(matches) if matches else 0
    avg_m = sum(matches) / len(matches) if matches else 0.0
    novel = sum(1 for m in matches if m < 5) / len(matches) if matches else 1.0
    return {'max_match': max_m, 'avg_match': avg_m, 'novelty_ratio': novel}


def evaluate_korean_quality(generated_text, prompt_text=''):
    eojeols = generated_text.split()
    if not eojeols:
        return {'corpus_recall': 0.0, 'josa_accuracy': 0.0, 'avg_valid_run': 0.0,
                'topic_coherence': 0.0, 'prompt_relevance': 0.0,
                'max_match': 0, 'avg_match': 0.0, 'novelty_ratio': 1.0}

    # 1. 코퍼스 재현율
    valid_count = sum(1 for e in eojeols if e in _eojeol_set)
    corpus_recall = valid_count / len(eojeols)

    # 2. 조사 정합률
    josa_correct = josa_total = 0
    for eojeol in eojeols:
        if len(eojeol) < 2: continue
        last, prev = eojeol[-1], eojeol[-2]
        if last in _BATCHIM_JOSA or last in _NO_BATCHIM_JOSA:
            if not ('\uAC00' <= prev <= '\uD7A3'): continue
            josa_total += 1
            if has_jongsung(prev) and last in _BATCHIM_JOSA: josa_correct += 1
            elif not has_jongsung(prev) and last in _NO_BATCHIM_JOSA: josa_correct += 1
    josa_accuracy = josa_correct / max(josa_total, 1)

    # 3. 유효구길이
    runs, cur = [], 0
    for e in eojeols:
        if e in _eojeol_set: cur += 1
        else:
            if cur > 0: runs.append(cur)
            cur = 0
    if cur > 0: runs.append(cur)
    avg_valid_run = sum(runs) / max(len(runs), 1) if runs else 0.0

    # ★ 4. 주제 일관성 (Topic Coherence)
    # 연속 문장 간 내용어 공유 비율
    sentences = re.split(r'[.!?\n]+', generated_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 3]
    coherent_pairs = 0
    total_pairs = 0
    for i in range(len(sentences) - 1):
        words_a = set(extract_content_words(sentences[i]))
        words_b = set(extract_content_words(sentences[i + 1]))
        if words_a and words_b:
            total_pairs += 1
            # 2글자 이상 공유하는 내용어가 있으면 coherent
            shared = words_a & words_b
            if shared or any(a[:2] == b[:2] for a in words_a for b in words_b if len(a) >= 2 and len(b) >= 2):
                coherent_pairs += 1
    topic_coherence = coherent_pairs / max(total_pairs, 1)

    # ★ 5. 프롬프트 관련성 (Prompt Relevance)
    # 프롬프트의 핵심어가 생성문에 등장하는 비율
    prompt_words = extract_content_words(prompt_text)
    if prompt_words:
        found = 0
        gen_text_flat = generated_text
        for pw in prompt_words:
            if pw in gen_text_flat or pw[:2] in gen_text_flat:
                found += 1
        prompt_relevance = found / len(prompt_words)
    else:
        prompt_relevance = 0.0

    # ★ 6. 신규성 (Novelty) — 암기 vs 생성 판별
    nov = measure_novelty(generated_text, _corpus_text)

    return {
        'corpus_recall': corpus_recall,
        'josa_accuracy': josa_accuracy,
        'avg_valid_run': avg_valid_run,
        'topic_coherence': topic_coherence,
        'prompt_relevance': prompt_relevance,
        'max_match': nov['max_match'],
        'avg_match': nov['avg_match'],
        'novelty_ratio': nov['novelty_ratio'],
    }


# ============================================================
# [SECTION 9] GENERATION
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
    return idx2char_global.get(ids[torch.multinomial(probs, 1)].item(), ' ')


@torch.no_grad()
def prime_generation(prompt):
    prompt_ids = [char2idx.get(c, 0) for c in prompt]
    if not prompt_ids: return None, None, None, None
    mamba_states = commit_state = rwkv_states = last_logits = None
    model_ref = unwrap_model(model)
    for start in range(0, len(prompt_ids), SEQ_LEN):
        chunk = prompt_ids[start:start+SEQ_LEN]
        cids = torch.tensor([chunk], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, mamba_states, commit_state, rwkv_states = model_ref(
                cids, mamba_states=mamba_states if STATE_PASSING else None,
                commit_state=commit_state if STATE_PASSING else None,
                rwkv_states=rwkv_states if STATE_PASSING else None, return_state=True)
        if STATE_PASSING:
            mamba_states = detach_mamba_states(mamba_states)
            commit_state = detach_commit_state(commit_state)
            rwkv_states = detach_rwkv_states(rwkv_states)
    return last_logits, mamba_states, commit_state, rwkv_states


@torch.no_grad()
def generate_text(prompt, max_new=GEN_MAX_NEW_TOKENS, temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    result = prompt
    model_ref = unwrap_model(model)
    last_logits, mamba_states, commit_state, rwkv_states = prime_generation(prompt)
    if last_logits is None:
        seed = torch.tensor([[char2idx.get(' ', 0)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, mamba_states, commit_state, rwkv_states = model_ref(
                seed, mamba_states=None, commit_state=None, rwkv_states=None, return_state=True)
    for _ in range(max_new):
        nc = sample_from_logits(last_logits[0, -1].float(), temperature=temperature, top_k=top_k)
        result += nc
        nids = torch.tensor([[char2idx.get(nc, 0)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, mamba_states, commit_state, rwkv_states = model_ref(
                nids, mamba_states=mamba_states if STATE_PASSING else None,
                commit_state=commit_state if STATE_PASSING else None,
                rwkv_states=rwkv_states if STATE_PASSING else None, return_state=True)
        if STATE_PASSING:
            mamba_states = detach_mamba_states(mamba_states)
            commit_state = detach_commit_state(commit_state)
            rwkv_states = detach_rwkv_states(rwkv_states)
    return result


def run_poetry_test(ep_num):
    unwrap_model(model).eval()
    print(f"\n{'='*60}")
    print(f"📝 EP {ep_num} — 시 생성 테스트 (GLIM v8.0 FiLM+Commit)")
    print(f"{'='*60}")
    all_metrics = []
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] 프롬프트: {prompt}")
        print('-' * 40)
        gen = generate_text(prompt)
        print(gen)
        generated_part = gen[len(prompt):]
        metrics = evaluate_korean_quality(generated_part, prompt_text=prompt)
        all_metrics.append(metrics)
        print(f"  📊 코퍼스재현: {metrics['corpus_recall']:.1%} | "
              f"조사정합: {metrics['josa_accuracy']:.1%} | "
              f"유효구길이: {metrics['avg_valid_run']:.1f}")
        print(f"  🧠 주제일관: {metrics['topic_coherence']:.1%} | "
              f"프롬프트관련: {metrics['prompt_relevance']:.1%}")
        print(f"  🔬 신규성: {metrics['novelty_ratio']:.1%} | "
              f"최장일치: {metrics['max_match']}자 | "
              f"평균일치: {metrics['avg_match']:.1f}자")

    avg = {k: sum(m[k] for m in all_metrics) / len(all_metrics) for k in all_metrics[0]}
    print(f"\n📊 EP {ep_num} 평균 — 재현: {avg['corpus_recall']:.1%} | "
          f"조사: {avg['josa_accuracy']:.1%} | 유효구: {avg['avg_valid_run']:.1f}")
    print(f"🧠 EP {ep_num} 평균 — 주제일관: {avg['topic_coherence']:.1%} | "
          f"프롬프트관련: {avg['prompt_relevance']:.1%}")
    print(f"🔬 EP {ep_num} 평균 — 신규성: {avg['novelty_ratio']:.1%} | "
          f"최장일치: {avg['max_match']:.0f}자 | 평균일치: {avg['avg_match']:.1f}자")
    print(f"✅ EP {ep_num} 시 생성 완료!")
    return avg


# ============================================================
# [SECTION 10] TRAINING
# ============================================================
def evaluate_stream(stream_x, stream_y, positions, max_chunks=None):
    total_loss = count = 0
    mamba_states = commit_state = rwkv_states = None
    model_ref = unwrap_model(model)
    with torch.no_grad():
        for ci, pos in enumerate(positions):
            if max_chunks is not None and ci >= max_chunks: break
            bi_t, bt_t = stream_batch(stream_x, stream_y, pos)
            with autocast_ctx():
                logits, mamba_states, commit_state, rwkv_states = model_ref(
                    bi_t, mamba_states=mamba_states if STATE_PASSING else None,
                    commit_state=commit_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None, return_state=True)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), bt_t.reshape(-1))
            if STATE_PASSING:
                mamba_states = detach_mamba_states(mamba_states)
                commit_state = detach_commit_state(commit_state)
                rwkv_states = detach_rwkv_states(rwkv_states)
            total_loss += loss.item()
            count += 1
    return total_loss / max(count, 1)


model = GLIMv8LM(
    vocab_size=len(char2idx), cho_dim=cho_dim, jung_dim=jung_dim, jong_dim=jong_dim,
    cho_table=cho_table, jung_table=jung_table, jong_table=jong_table,
    gahwoek_plus_feat=gahwoek_plus_feat, char2idx=char2idx,
    aux_cho_tbl=aux_cho_tbl, aux_jung_tbl=aux_jung_tbl, aux_jong_tbl=aux_jong_tbl,
    aux_dir_tbl=aux_dir_tbl, aux_compound_tbl=aux_compound_tbl,
).to(DEVICE)

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = len(train_positions)

total_params = sum(p.numel() for p in unwrap_model(model).parameters())
pool_params = sum(p.numel() for p in unwrap_model(model).phase_pool.parameters())
film_params = sum(p.numel() for p in unwrap_model(model).film.parameters())
mamba_params = sum(p.numel() for block in unwrap_model(model).mamba_blocks for p in block.parameters())
commit_params = sum(p.numel() for p in unwrap_model(model).commit_gate.parameters())
rwkv_params = sum(p.numel() for block in unwrap_model(model).rwkv_blocks for p in block.parameters())
aux_params = sum(p.numel() for n, p in unwrap_model(model).named_parameters() if 'aux_' in n and 'tbl' not in n)

print(f"\n🚀 GLIM v8.0 — FiLM 구조주입 + SemanticCommit + Aux")
print(f"   Total Params: {total_params:,}")
print(f"   PhasePool:    {pool_params:,}")
print(f"   ★ FiLM:       {film_params:,} (가획 구조 변조)")
print(f"   Mamba:        {mamba_params:,} ({N_MAMBA_LAYERS}층)")
print(f"   CommitGate:   {commit_params:,} (w→s 커밋)")
print(f"   RWKV:         {rwkv_params:,} ({N_RWKV_LAYERS}층)")
print(f"   ★ Aux heads:  {aux_params:,} (초/중/종/방향/겹받침)")
print(f"   SEQ_LEN: {SEQ_LEN} | State Passing: {STATE_PASSING}")
print(f"   BATCH: {BATCH_SIZE} | LR: {LR} | HIDDEN: {HIDDEN}")
print(f"   HAMMING_ALPHA: {HAMMING_ALPHA} | AUX_ALPHA: {AUX_ALPHA_START}→{AUX_ALPHA_END} (decay)")
print(f"   Batches/EP: {n_batches:,}")
print(f"   비교 기준: BPE baseline Val BPC 2.7596 (EP1)")
print(f"   비교 기준: GLIM v3.0  Val BPC 3.2375 (EP1)")
print(f"   비교 기준: GLIM v7.0  Val BPC 3.3746 (EP1)\n")

best_val = float('inf')

for ep in range(EPOCHS):
    model.train()
    total_ce = total_ham = total_aux = count = 0
    mamba_states = commit_state = rwkv_states = None

    for batch_idx, pos in enumerate(train_positions):
        t_start = time.time()
        bi_t, bt_t = stream_batch(train_stream_x, train_stream_y, pos)
        t_pack = (time.time() - t_start) * 1000

        t_compute_start = time.time()
        profile_this = PROFILE_TIMING and (batch_idx % LOG_EVERY == 0)
        with autocast_ctx():
            if profile_this:
                logits, next_mamba, next_commit, next_rwkv, aux, ti = model(
                    bi_t, mamba_states=mamba_states if STATE_PASSING else None,
                    commit_state=commit_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True, return_aux=True, profile_timing=True)
            else:
                logits, next_mamba, next_commit, next_rwkv, aux = model(
                    bi_t, mamba_states=mamba_states if STATE_PASSING else None,
                    commit_state=commit_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True, return_aux=True)

            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), bt_t.reshape(-1))
            ham_loss = compute_hamming_penalty(logits, bt_t, hamming_matrix)
            aux_loss = compute_aux_loss(aux, bi_t, unwrap_model(model))
            # Aux decay: 진행률에 따라 선형 감소 (초반 구조학습 → 후반 LM 집중)
            progress = (ep * n_batches + batch_idx) / (EPOCHS * n_batches)
            aux_alpha = AUX_ALPHA_START + (AUX_ALPHA_END - AUX_ALPHA_START) * progress
            loss = ce_loss + HAMMING_ALPHA * ham_loss + aux_alpha * aux_loss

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

        if DEVICE.type == 'cuda': torch.cuda.synchronize()
        t_compute = (time.time() - t_compute_start) * 1000
        if STATE_PASSING:
            mamba_states = detach_mamba_states(next_mamba)
            commit_state = detach_commit_state(next_commit)
            rwkv_states = detach_rwkv_states(next_rwkv)

        total_ce += ce_loss.item()
        total_ham += ham_loss.item()
        total_aux += aux_loss.item()
        count += 1
        smp_s = int(bi_t.size(0) / ((t_pack + t_compute) / 1000)) if (t_pack + t_compute) > 0 else 0

        if batch_idx % LOG_EVERY == 0:
            film_s = torch.tanh(unwrap_model(model).film.film_scale).item()
            commit_s = torch.tanh(unwrap_model(model).commit_gate.commit_scale).item()
            msg = (f"EP {ep+1} | Batch {batch_idx}/{n_batches} | "
                   f"CE: {ce_loss.item():.4f} | Ham: {ham_loss.item():.4f} | "
                   f"Aux: {aux_loss.item():.4f} (α{aux_alpha:.3f}) | FiLM: {film_s:.3f} | "
                   f"Commit: {commit_s:.3f} | "
                   f"PPL: {math.exp(min(ce_loss.item(), 20)):.2f} | {smp_s} smp/s")
            if profile_this:
                msg += (f" | phase: {ti['phase_ms']:.0f}ms | mamba: {ti['mamba_ms']:.0f}ms"
                        f" | commit: {ti['commit_ms']:.0f}ms | rwkv: {ti['rwkv_ms']:.0f}ms")
            print(msg)

        if batch_idx > 0 and batch_idx % MINI_VAL_EVERY == 0:
            model.eval()
            mini_ce = evaluate_stream(val_stream_x, val_stream_y, val_positions, max_chunks=MINI_VAL_CHUNKS)
            print(f"[MiniVal] BPC: {mini_ce/math.log(2):.4f} | PPL: {math.exp(min(mini_ce,20)):.2f}")
            model.train()

    avg_ce = total_ce / count
    avg_ham = total_ham / count
    avg_aux = total_aux / count

    model.eval()
    val_ce = evaluate_stream(val_stream_x, val_stream_y, val_positions)
    val_bpc = val_ce / math.log(2)

    print(f"✅ EP {ep+1} | Train CE: {avg_ce:.4f} | Ham: {avg_ham:.4f} | Aux: {avg_aux:.4f} | "
          f"Val CE: {val_ce:.4f} | Val PPL: {math.exp(min(val_ce,20)):.2f} | Val BPC: {val_bpc:.4f}")

    if val_ce < best_val:
        best_val = val_ce

    quality = run_poetry_test(ep + 1)
    model.train()

best_bpc = best_val / math.log(2)
print(f"\n{'='*60}")
print('🏆 GLIM v8.0 FiLM+Commit 완료!')
print(f"   Best Val CE: {best_val:.4f} | Best Val BPC: {best_bpc:.4f}")
print('   ────────────────────────────────')
print('   BPE baseline:  Val BPC 2.7596')
print('   GLIM v3.0:     Val BPC 3.2375')
print('   GLIM v4.3:     Val BPC 2.7960')
print('   GLIM v7.0:     Val BPC 3.3746')
print(f"   GLIM v8.0:     Val BPC {best_bpc:.4f}")
print(f"{'='*60}")
