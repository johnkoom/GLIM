# ============================================================
# GLIM v20.0 — Bit Overlap Similarity: 비트 겹침으로 의미를 찾는다
# ============================================================
#
# 버전 메모:
# v3~v14: 외부 필터 전부 실패. 밖에서 꾸미기는 의미 창발 못 함.
# v15-v16: 공명계 — 문법은 잡았지만 의미 연결 실패.
# v18.0: Hebbian Memory — PPL 25까지 떨어졌지만 시는 여전히 의미 없는 구조 패턴 복사.
#        → 원인: Hebbian k,v가 hidden state에서 나옴 → GLIM 비트 구조가 희석됨.
#        → 원인: RWKV에 "현재 입력이 문맥과 얼마나 비슷한가" 신호가 없음.
#
# v20.0 핵심 발견 (논문 근거):
# - 뇌는 유사도를 "활성 뉴런 겹침(overlap)"으로 판단 (Barron 2021)
# - 초파리 뇌가 binary sparse code의 overlap으로 유사 냄새를 분류 (Dasgupta 2017, Science)
# - Cortical.io: 16384비트 SDR에서 AND+popcount로 의미 유사도 계산 (de Sousa Webber 2015)
# - GLIM 130비트는 이미 구조화된 binary code → overlap = 유사도를 바로 쓸 수 있다
#
# v20.0 새 메커니즘:
# 1. Bit Overlap Context (BOC):
#    - ctx = decay * ctx + current_glim_bits (running fingerprint)
#    - overlap = sum(bits * ctx) / sum(ctx) (정규화된 겹침)
#    - RWKV decay 조절: 높은 overlap → 강한 retention (같은 주제 유지)
# 2. GLIM-keyed Hebbian:
#    - v18은 hidden state에서 k 추출 → GLIM 구조 정보 소실
#    - v20은 원본 GLIM 비트에서 k 추출 → M이 "구조 → 의미" 직접 매핑
#    - 모든 레이어에 원본 GLIM 비트 전달 (변환된 hidden이 아니라)
#
# v20.0 구성:
# - raw GLIM bit table → backend 직결 (v14 유지)
# - ★ RWKVTimeMixing에 BOC + GLIM-keyed Hebbian
# - SpikeGPT token shift + spike channel mixer 유지
# - 공명/FiLM/Commit/Mamba 없음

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
    print(f"GPU mem clean. Used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
    SAVE_PATH = '/content/drive/MyDrive/glim_v20_bitoverlap_best.pt'
    LATEST_SAVE_PATH = '/content/drive/MyDrive/glim_v20_bitoverlap_latest.pt'
except Exception:
    CORPUS_PATH = 'korean_corpus.txt'
    SAVE_PATH = 'glim_v20_bitoverlap_best.pt'
    LATEST_SAVE_PATH = 'glim_v20_bitoverlap_latest.pt'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PIN_MEMORY = DEVICE.type == 'cuda'
USE_SCALER = DEVICE.type == 'cuda' and hasattr(torch.cuda.amp, 'GradScaler')
if USE_SCALER:
    scaler = torch.cuda.amp.GradScaler()

def autocast_ctx():
    if DEVICE.type == 'cuda':
        return torch.amp.autocast('cuda', dtype=torch.float16)
    return torch.amp.autocast('cpu', enabled=False)

SEQ_LEN = 64
BATCH_SIZE = 512
EPOCHS = 5
LR = 4e-4
GRAD_ACCUM_STEPS = 1
CORPUS_CHARS = 50_000_000
HAMMING_ALPHA = 0.0
AUX_ALPHA_START = 0.0
AUX_ALPHA_END = 0.0
RAW_UTF8_BITS = 16

# ★ v20: Hebbian + Bit Overlap params — 트랜스포머급 연상 용량
HEBB_KEY_DIM = 256       # 512는 OOM. 트랜스포머의 절반. 현실적 최대.
HEBB_DECAY_INIT = 0.95
HEBB_STRENGTH = 0.3
CTX_DECAY_INIT = 0.95    # context fingerprint decay (높을수록 긴 문맥 기억)
OVERLAP_STRENGTH_INIT = 0.3  # overlap이 decay에 미치는 영향 (학습 가능)
OVERLAP_DECAY_MAX = 0.995    # decay 상한 (state explosion 방지)

N_MAMBA_LAYERS = 0
N_RWKV_LAYERS = 8
D_STATE = 16
D_CONV = 4
EXPAND = 1

GAHWOEK_PLUS_DIM = 8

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

print(f"Device: {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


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


def jong_to_glim_bits(jong):
    if not jong:
        return ''
    if jong in CONSONANT_BITS:
        return CONSONANT_BITS[jong]
    parts = COMPOUND_JONG_PARTS.get(jong)
    if not parts:
        return ''
    encoded_parts = [CONSONANT_BITS.get(part, '') for part in parts]
    encoded_parts = [bits for bits in encoded_parts if bits]
    if not encoded_parts:
        return ''
    return '01'.join(encoded_parts)


def has_jongsung(char):
    if '\uAC00' <= char <= '\uD7A3':
        return (ord(char) - 0xAC00) % 28 != 0
    return False


def build_raw_glim_table(char2idx, utf8_bits=RAW_UTF8_BITS):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    max_cho_bits = max(len(CONSONANT_BITS.get(c, '')) for c in CHOSUNG_LIST)
    max_jung_bits = max(len(VOWEL_BITS.get(v, '')) for v in JUNGSUNG_LIST)
    max_jong_bits = max(len(jong_to_glim_bits(j)) for j in JONGSUNG_LIST)

    cho_id_dim = len(CHOSUNG_LIST)
    jung_id_dim = len(JUNGSUNG_LIST)
    jong_id_dim = len(JONGSUNG_LIST)
    meta_dim = 3

    cho_bits_off = 0
    cho_id_off = cho_bits_off + max_cho_bits
    jung_bits_off = cho_id_off + cho_id_dim
    jung_id_off = jung_bits_off + max_jung_bits
    jong_bits_off = jung_id_off + jung_id_dim
    jong_id_off = jong_bits_off + max_jong_bits
    meta_off = jong_id_off + jong_id_dim
    utf8_off = meta_off + meta_dim
    feat_dim = utf8_off + utf8_bits
    table = torch.zeros(V, feat_dim, dtype=torch.float32)

    for idx in range(V):
        char = idx2char.get(idx, '')
        if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
            cho, jung, jong = decompose_syllable(char)
            cho_bits = CONSONANT_BITS.get(cho, '')
            for j, b in enumerate(cho_bits):
                table[idx, cho_bits_off + j] = float(b)
            table[idx, cho_id_off + CHO_TO_INDEX[cho]] = 1.0
            jung_bits = VOWEL_BITS.get(jung, '')
            for j, b in enumerate(jung_bits):
                table[idx, jung_bits_off + j] = float(b)
            table[idx, jung_id_off + JUNG_TO_INDEX[jung]] = 1.0
            jong_bits = jong_to_glim_bits(jong)
            for j, b in enumerate(jong_bits):
                table[idx, jong_bits_off + j] = float(b)
            table[idx, jong_id_off + JONG_TO_INDEX[jong]] = 1.0
            table[idx, meta_off] = 1.0
            table[idx, meta_off + 1] = 1.0 if jong else 0.0
        else:
            table[idx, meta_off + 2] = 1.0
            raw = char.encode('utf-8', errors='ignore')
            for bit in range(utf8_bits):
                byte_i = bit // 8
                if byte_i >= len(raw):
                    break
                if (raw[byte_i] >> (7 - (bit % 8))) & 1:
                    table[idx, utf8_off + bit] = 1.0

    print(
        f"Raw GLIM table: V={V}, cho={max_cho_bits}+{cho_id_dim}, "
        f"jung={max_jung_bits}+{jung_id_dim}, jong={max_jong_bits}+{jong_id_dim}, dim={feat_dim}"
    )
    return table, feat_dim


# ============================================================
# [SECTION 2A] PHASE TABLES (legacy, 사용 안 함)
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
            cho_table[idx, -1] = 1.0
            jung = JUNGSUNG_LIST[jung_idx]
            jung_bits = VOWEL_BITS.get(jung, '')
            for j, b in enumerate(jung_bits):
                jung_table[idx, j] = float(b)
            jung_dir = VOWEL_BITS.get(jung, '')
            if jung_dir:
                jung_table[idx, max_jung] = float(jung_dir[0]) if len(jung_dir) > 0 else 0
                jung_table[idx, max_jung + 1] = float(jung_dir[-1]) if len(jung_dir) > 1 else 0
            jong = JONGSUNG_LIST[jong_idx]
            if jong:
                jong_bits = CONSONANT_BITS.get(jong, '')
                for j, b in enumerate(jong_bits):
                    jong_table[idx, j] = float(b)
                jong_table[idx, -1] = 1.0
    return cho_table, jung_table, jong_table, cho_dim, jung_dim, jong_dim


# ============================================================
# [SECTION 2B] 가획 구조 피처 (legacy)
# ============================================================
N_CHO_AUX = len(CHOSUNG_LIST)
N_JUNG_AUX = len(JUNGSUNG_LIST)
N_JONG_AUX = len(JONGSUNG_LIST)
N_DIR_AUX = 4
N_COMPOUND_AUX = 1


def _encode_gahwoek_jong(jong):
    if not jong:
        return [0]*GAHWOEK_PLUS_DIM
    feats = [0]*GAHWOEK_PLUS_DIM
    feats[3] = 1
    single = jong if jong not in COMPOUND_JONG_PARTS else COMPOUND_JONG_PARTS[jong][0]
    g = GAHWOEK.get(single)
    if g:
        feats[4] = g[0]
        feats[5] = g[1]
    feats[6] = 1 if jong in COMPOUND_JONG_PARTS else 0
    feats[7] = len(COMPOUND_JONG_PARTS.get(jong, (jong,)))
    return feats


def build_gahwoek_plus_features(char2idx):
    V = len(char2idx)
    table = torch.zeros(V, GAHWOEK_PLUS_DIM, dtype=torch.float32)
    for char, idx in char2idx.items():
        if '\uAC00' <= char <= '\uD7A3':
            d = decompose_syllable(char)
            if d is None: continue
            cho, jung, jong = d
            g = GAHWOEK.get(cho)
            feats = [0]*GAHWOEK_PLUS_DIM
            if g:
                feats[0] = g[0]
                feats[1] = g[1]
            feats[2] = 1 if cho in DOUBLE_CHO else 0
            jong_f = _encode_gahwoek_jong(jong)
            feats[3:] = jong_f[3:]
            for j, val in enumerate(feats):
                table[idx, j] = float(val)
    return table


def direction_multilabel(jung):
    bits = VOWEL_BITS.get(jung, '')
    if not bits:
        return [0, 0, 0, 0]
    return [
        1 if '1' in bits[:2] else 0,
        1 if bits.startswith('0') else 0,
        1 if bits.startswith('11') else 0,
        1 if bits.startswith('01') else 0,
    ]


def build_structure_label_tables(char2idx):
    V = len(char2idx)
    cho_tbl = torch.zeros(V, dtype=torch.long)
    jung_tbl = torch.zeros(V, dtype=torch.long)
    jong_tbl = torch.zeros(V, dtype=torch.long)
    dir_tbl = torch.zeros(V, N_DIR_AUX, dtype=torch.float32)
    compound_tbl = torch.zeros(V, N_COMPOUND_AUX, dtype=torch.float32)
    for char, idx in char2idx.items():
        if '\uAC00' <= char <= '\uD7A3':
            d = decompose_syllable(char)
            if d:
                cho, jung, jong = d
                cho_tbl[idx] = CHO_TO_INDEX.get(cho, 0)
                jung_tbl[idx] = JUNG_TO_INDEX.get(jung, 0)
                jong_tbl[idx] = JONG_TO_INDEX.get(jong, 0)
                dir_tbl[idx] = torch.tensor(direction_multilabel(jung), dtype=torch.float32)
                compound_tbl[idx, 0] = 1.0 if jong in COMPOUND_JONG_PARTS else 0.0
    return cho_tbl, jung_tbl, jong_tbl, dir_tbl, compound_tbl


def build_hamming_matrix(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    bit_vecs = []
    max_bits = 0
    for i in range(V):
        ch = idx2char.get(i, '')
        bits_str = char_to_glim_bits(ch) if (len(ch) == 1 and '\uAC00' <= ch <= '\uD7A3') else ''
        bit_vecs.append(bits_str)
        if len(bits_str) > max_bits:
            max_bits = len(bits_str)
    mat = torch.zeros(V, max_bits, dtype=torch.float32)
    for i, bv in enumerate(bit_vecs):
        for j, b in enumerate(bv):
            mat[i, j] = float(b)
    hamming = torch.cdist(mat, mat, p=0)
    hamming = hamming / max(max_bits, 1)
    return hamming


# ============================================================
# [SECTION 4A] Mamba / SSM (legacy, 0층)
# ============================================================
class SelectiveSSM(nn.Module):
    def __init__(self, d_inner, d_state=16):
        super().__init__()
        self.d_state = d_state
        self.A = nn.Parameter(-torch.ones(d_inner, d_state))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.dt_proj = nn.Linear(d_inner, d_inner, bias=True)
        self.B_proj = nn.Linear(d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(d_inner, d_state, bias=False)

    def forward(self, x, h_prev=None):
        B_batch, T, D = x.shape
        dt = F.softplus(self.dt_proj(x))
        B_seq = self.B_proj(x)
        C_seq = self.C_proj(x)
        A_exp = torch.exp(self.A.unsqueeze(0).unsqueeze(0) * dt.unsqueeze(-1))
        if h_prev is None:
            h = torch.zeros(B_batch, D, self.d_state, device=x.device, dtype=x.dtype)
        else:
            h = h_prev
        ys = []
        for t in range(T):
            h = A_exp[:, t] * h + (dt[:, t] * x[:, t]).unsqueeze(-1) * B_seq[:, t].unsqueeze(-2)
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
# [SECTION 4B] RWKV + Bit Overlap + GLIM-keyed Hebbian
# ============================================================
class RWKVTimeMixing(nn.Module):
    def __init__(self, dim, glim_dim):
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)

        # ★ GLIM-keyed Hebbian: k는 원본 GLIM 비트에서, v는 hidden state에서
        self.hebb_k_proj = nn.Linear(glim_dim, HEBB_KEY_DIM, bias=False)  # GLIM bits → 32
        self.hebb_v_proj = nn.Linear(dim, HEBB_KEY_DIM, bias=False)       # hidden v → 32
        self.hebb_out_proj = nn.Linear(HEBB_KEY_DIM, dim, bias=False)     # 32 → dim
        self.hebb_decay_logit = nn.Parameter(torch.tensor(0.0))
        self.hebb_gate = nn.Parameter(torch.tensor(-1.0))  # sigmoid → ~0.27

        # ★ Bit Overlap Context: GLIM 비트 fingerprint로 주제 유사도 계산
        self.ctx_decay_logit = nn.Parameter(torch.tensor(2.0))  # sigmoid → ~0.88, 학습으로 조정
        self.overlap_strength = nn.Parameter(torch.tensor(-0.5))  # sigmoid → ~0.38, 학습

    def forward(self, x, glim_bits, state=None, return_state=False):
        """
        x: [B, T, dim] — hidden states (transformed by previous layers)
        glim_bits: [B, T, glim_dim] — 원본 GLIM 비트 (모든 레이어에 동일하게 전달)
        """
        B, T, D = x.shape
        glim_dim = glim_bits.shape[2]

        xp = torch.zeros_like(x)
        if state is None:
            prev_x = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            a = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            b = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            M = torch.zeros(B, HEBB_KEY_DIM, HEBB_KEY_DIM, device=x.device, dtype=x.dtype)
            ctx = torch.zeros(B, glim_dim, device=x.device, dtype=x.dtype)
        else:
            prev_x, a, b, M, ctx = state

        xp[:, 0] = prev_x
        xp[:, 1:] = x[:, :-1]
        mr, mk, mv = torch.sigmoid(self.mu_r), torch.sigmoid(self.mu_k), torch.sigmoid(self.mu_v)
        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * xp))
        k = self.W_k(mk * x + (1 - mk) * xp)
        v = self.W_v(mv * x + (1 - mv) * xp)
        out = torch.zeros_like(x)

        w_decay = torch.exp(torch.clamp(self.w, max=0.0)).to(dtype=x.dtype)
        hebb_decay = torch.sigmoid(self.hebb_decay_logit).to(dtype=x.dtype)
        hebb_mix = torch.sigmoid(self.hebb_gate).to(dtype=x.dtype)
        ctx_decay = torch.sigmoid(self.ctx_decay_logit).to(dtype=x.dtype)
        ovlp_str = torch.sigmoid(self.overlap_strength).to(dtype=x.dtype)

        for t in range(T):
            # ★ Bit Overlap: 현재 GLIM 비트와 context fingerprint의 겹침
            g_t = glim_bits[:, t]  # [B, glim_dim]
            ctx_sum = ctx.sum(dim=-1, keepdim=True).clamp(min=1.0)
            overlap = (g_t * ctx).sum(dim=-1, keepdim=True) / ctx_sum  # [B, 1] 정규화 겹침

            # Overlap으로 RWKV decay 조절: 높은 겹침 → 강한 retention
            eff_decay = w_decay + ovlp_str * overlap * (1.0 - w_decay)
            eff_decay = torch.clamp(eff_decay, min=0.0, max=OVERLAP_DECAY_MAX)

            # Context fingerprint 업데이트
            ctx = ctx_decay * ctx + (1.0 - ctx_decay) * g_t

            # RWKV 출력 (overlap-modulated decay 사용)
            wk = torch.exp(torch.clamp(self.w + k[:, t], max=30.0)).to(dtype=x.dtype)
            rwkv_out = (a + wk * v[:, t]) / (b + wk + 1e-8)

            # ★ GLIM-keyed Hebbian: GLIM 비트로 조회, hidden v로 기록
            hk = self.hebb_k_proj(g_t)         # [B, 256] — GLIM 구조 기반 key
            hv = self.hebb_v_proj(v[:, t])      # [B, 256] — hidden 의미 기반 value

            # ★ OOM 방지: M은 detach, 현재 스텝만 gradient 유지
            M_frozen = M.detach()
            new_assoc = torch.bmm(hv.unsqueeze(-1), hk.unsqueeze(-2))  # 현재 연결 (gradient 있음)
            M_live = M_frozen + (1 - hebb_decay) * new_assoc  # recall용 (gradient 흐름)
            recalled = torch.bmm(M_live, hk.unsqueeze(-1)).squeeze(-1)  # [B, 256] — 연상
            hebb_out = self.hebb_out_proj(recalled)  # [B, dim]

            # RWKV + Hebbian 혼합
            out[:, t] = rwkv_out + hebb_mix * hebb_out

            # RWKV state update (overlap-modulated decay)
            a = eff_decay * a + wk * v[:, t]
            b = eff_decay * b + wk

            # Hebbian synapse update (detach로 gradient 축적 방지)
            M = (hebb_decay * M_frozen + (1 - hebb_decay) * new_assoc.detach())

        out = self.W_o(r * out)
        if return_state:
            return out, (x[:, -1], a, b, M.detach(), ctx.detach())
        return out


class SquaredReLU(nn.Module):
    def forward(self, x):
        return torch.relu(x).pow(2)


class SurrogateSpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        surrogate = 1.0 / (1.0 + x.abs()).pow(2)
        return grad_output * surrogate


def spike_fn(x):
    return SurrogateSpikeFn.apply(x)


class TokenShift(nn.Module):
    def __init__(self, dim):
        super().__init__()
        base = torch.linspace(-2.0, 2.0, dim)
        self.mix_logit = nn.Parameter(base)

    def forward(self, x, prev=None):
        B, T, D = x.shape
        xp = torch.zeros_like(x)
        if prev is None:
            prev = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        xp[:, 0] = prev
        xp[:, 1:] = x[:, :-1]
        mix = torch.sigmoid(self.mix_logit).view(1, 1, -1)
        return x * (1.0 - mix) + xp * mix, x[:, -1]


class SpikeChannelMixer(nn.Module):
    def __init__(self, dim, expand=4):
        super().__init__()
        inner = dim * expand
        self.key = nn.Linear(dim, inner, bias=False)
        self.value = nn.Linear(inner, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.inner_ln = nn.LayerNorm(inner)

    def forward(self, x):
        k = self.key(x)
        s = spike_fn(self.inner_ln(k))
        v = self.value(s)
        r = torch.sigmoid(self.receptance(x))
        return r * v


class SpikeGPTBackBlock(nn.Module):
    def __init__(self, dim, glim_dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.shift_tm = TokenShift(dim)
        self.shift_cm = TokenShift(dim)
        self.tm = RWKVTimeMixing(dim, glim_dim)
        self.cm = SpikeChannelMixer(dim)

    def forward(self, x, glim_bits, state=None, return_state=False):
        if state is None:
            shift_prev = tm_prev_x = tm_a = tm_b = tm_M = tm_ctx = cm_prev = None
        else:
            shift_prev, tm_prev_x, tm_a, tm_b, tm_M, tm_ctx, cm_prev = state

        x_ln = self.ln1(x)
        x_shift, new_shift_prev = self.shift_tm(x_ln, shift_prev)
        tm_state = None if tm_prev_x is None else (tm_prev_x, tm_a, tm_b, tm_M, tm_ctx)
        tm_out, new_tm_state = self.tm(x_shift, glim_bits, state=tm_state, return_state=True)
        x = x + tm_out

        x_ln2 = self.ln2(x)
        cm_shift, new_cm_prev = self.shift_cm(x_ln2, cm_prev)
        x = x + self.cm(cm_shift)

        if return_state:
            new_tm_prev_x, new_tm_a, new_tm_b, new_tm_M, new_tm_ctx = new_tm_state
            return x, (new_shift_prev, new_tm_prev_x, new_tm_a, new_tm_b, new_tm_M, new_tm_ctx, new_cm_prev)
        return x


# ============================================================
# [SECTION 4C] RAW GLIM -> BACKEND DIRECT
# ============================================================
class GLIMv20LM(nn.Module):
    """GLIM v20.0: Bit Overlap Similarity + GLIM-keyed Hebbian."""

    def __init__(self, vocab_size, raw_glim_table):
        super().__init__()
        self.register_buffer('raw_glim_table', raw_glim_table)
        self.input_dim = raw_glim_table.shape[1]

        self.mamba_blocks = nn.ModuleList([])
        self.commit_gate = None
        self.rwkv_blocks = nn.ModuleList([
            SpikeGPTBackBlock(self.input_dim, self.input_dim) for _ in range(N_RWKV_LAYERS)
        ])
        self.head = nn.Linear(self.input_dim, vocab_size)

    def forward(self, char_ids, mamba_states=None, commit_state=None,
                rwkv_states=None, return_state=False, return_aux=False,
                profile_timing=False):
        timings = None
        if profile_timing:
            timings = {}
            def sync_now():
                if char_ids.device.type == 'cuda':
                    torch.cuda.synchronize()
            sync_now()
            t0 = time.perf_counter()

        # ★ 원본 GLIM 비트: 모든 레이어에 동일하게 전달
        glim_bits = self.raw_glim_table[char_ids]  # [B, T, glim_dim]
        states = glim_bits.clone()  # 첫 레이어 입력도 GLIM 비트

        if profile_timing:
            sync_now()
            timings['raw_ms'] = (time.perf_counter() - t0) * 1000.0
            timings['mamba_ms'] = 0.0
            timings['commit_ms'] = 0.0
            t_rwkv0 = time.perf_counter()

        next_mamba_states = []
        new_commit_state = None

        if rwkv_states is None:
            rwkv_states = [None] * N_RWKV_LAYERS
        next_rwkv_states = []
        for block, rs in zip(self.rwkv_blocks, rwkv_states):
            states, new_state = block(states, glim_bits, state=rs, return_state=True)
            next_rwkv_states.append(new_state)

        if profile_timing:
            sync_now()
            timings['rwkv_ms'] = (time.perf_counter() - t_rwkv0) * 1000.0
            t_head0 = time.perf_counter()

        logits = self.head(states)

        if profile_timing:
            sync_now()
            timings['head_ms'] = (time.perf_counter() - t_head0) * 1000.0
            timings['forward_ms'] = timings['raw_ms'] + timings['mamba_ms'] + timings['commit_ms'] + timings['rwkv_ms'] + timings['head_ms']

        aux = None
        if return_state:
            result = (logits, next_mamba_states, new_commit_state, next_rwkv_states)
            if return_aux:
                result = result + (aux,)
            if profile_timing:
                result = result + (timings,)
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

raw_glim_table, raw_glim_dim = build_raw_glim_table(char2idx)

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

print("Building eojeol dict...")
_eojeol_set = set(text.split())
print(f"Eojeol dict: {len(_eojeol_set):,}")
print(f"Corpus: {len(text):,} chars ({len(text)/1e6:.1f}M) | Vocab: {len(char2idx):,}")
print(f"Train: {train_stream_x.shape[0]:,} x {train_stream_x.shape[1]:,} | Val: {val_stream_x.shape[0]:,} x {val_stream_x.shape[1]:,}")
print(f"Train chunks/EP: {len(train_positions):,} | Val chunks: {len(val_positions):,}")
print(f"Raw GLIM dim: {raw_glim_dim:,}")

_corpus_text = text
del text_ids_np, train_ids_np, val_ids_np
gc.collect()


# ============================================================
# [SECTION 8] 한국어 품질 + 의미 이해 지표
# ============================================================
_BATCHIM_JOSA = {'이', '을', '은'}
_NO_BATCHIM_JOSA = {'가', '를', '는'}


def extract_content_words(text_str):
    eojeols = text_str.split()
    return [e for e in eojeols if len(e) >= 2 and any('\uAC00' <= c <= '\uD7A3' for c in e)]


def measure_novelty(gen_text, corpus, sample_step=3):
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

    valid_count = sum(1 for e in eojeols if e in _eojeol_set)
    corpus_recall = valid_count / len(eojeols)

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

    runs, cur = [], 0
    for e in eojeols:
        if e in _eojeol_set: cur += 1
        else:
            if cur > 0: runs.append(cur)
            cur = 0
    if cur > 0: runs.append(cur)
    avg_valid_run = sum(runs) / max(len(runs), 1) if runs else 0.0

    sentences = re.split(r'[.!?\n]+', generated_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 3]
    coherent_pairs = 0
    total_pairs = 0
    for i in range(len(sentences) - 1):
        words_a = set(extract_content_words(sentences[i]))
        words_b = set(extract_content_words(sentences[i + 1]))
        if words_a and words_b:
            total_pairs += 1
            shared = words_a & words_b
            if shared or any(a[:2] == b[:2] for a in words_a for b in words_b if len(a) >= 2 and len(b) >= 2):
                coherent_pairs += 1
    topic_coherence = coherent_pairs / max(total_pairs, 1)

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
    print(f"EP {ep_num} — Poetry Test (GLIM v20.0 Bit Overlap Similarity)")
    print(f"{'='*60}")
    all_metrics = []
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] prompt: {prompt}")
        print('-' * 40)
        gen = generate_text(prompt)
        print(gen)
        generated_part = gen[len(prompt):]
        metrics = evaluate_korean_quality(generated_part, prompt_text=prompt)
        all_metrics.append(metrics)
        print(f"  recall: {metrics['corpus_recall']:.1%} | "
              f"josa: {metrics['josa_accuracy']:.1%} | "
              f"valid_run: {metrics['avg_valid_run']:.1f}")
        print(f"  topic: {metrics['topic_coherence']:.1%} | "
              f"prompt_rel: {metrics['prompt_relevance']:.1%}")
        print(f"  novelty: {metrics['novelty_ratio']:.1%} | "
              f"max_match: {metrics['max_match']}ch | "
              f"avg_match: {metrics['avg_match']:.1f}ch")

    avg = {k: sum(m[k] for m in all_metrics) / len(all_metrics) for k in all_metrics[0]}
    print(f"\nEP {ep_num} AVG — recall: {avg['corpus_recall']:.1%} | "
          f"josa: {avg['josa_accuracy']:.1%} | valid_run: {avg['avg_valid_run']:.1f}")
    print(f"EP {ep_num} AVG — topic: {avg['topic_coherence']:.1%} | "
          f"prompt_rel: {avg['prompt_relevance']:.1%}")
    print(f"EP {ep_num} AVG — novelty: {avg['novelty_ratio']:.1%} | "
          f"max_match: {avg['max_match']:.0f}ch | avg_match: {avg['avg_match']:.1f}ch")
    print(f"EP {ep_num} poetry test done!")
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


model = GLIMv20LM(
    vocab_size=len(char2idx),
    raw_glim_table=raw_glim_table,
).to(DEVICE)

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = len(train_positions)

total_params = sum(p.numel() for p in unwrap_model(model).parameters())
rwkv_params = sum(p.numel() for block in unwrap_model(model).rwkv_blocks for p in block.parameters())

print(f"\nGLIM v20.0 — Bit Overlap Similarity + GLIM-keyed Hebbian")
print(f"   Total Params: {total_params:,}")
print(f"   Raw GLIM:     {raw_glim_dim:,} dims / char (no learned input embedding)")
print(f"   RWKV+Spike:   {rwkv_params:,} ({N_RWKV_LAYERS} layers)")
print(f"   ★ Hebbian:    key_dim={HEBB_KEY_DIM}, M={HEBB_KEY_DIM}x{HEBB_KEY_DIM}={HEBB_KEY_DIM**2}/layer")
print(f"   ★ BOC:        ctx_decay learnable, overlap_strength learnable")
print(f"   ★ Key source: raw GLIM bits (not hidden state)")
print(f"   SEQ_LEN: {SEQ_LEN} | State Passing: {STATE_PASSING}")
print(f"   BATCH: {BATCH_SIZE} | ACCUM: {GRAD_ACCUM_STEPS} | LR: {LR} | RAW_DIM: {raw_glim_dim}")
print(f"   Batches/EP: {n_batches:,}")
print(f"   Baseline: BPE PPL 33.70 | v18 Hebbian PPL 25.21 (EP2)")
print()

best_val = float('inf')

for ep in range(EPOCHS):
    model.train()
    total_ce = total_ham = total_aux = count = 0
    mamba_states = commit_state = rwkv_states = None
    opt.zero_grad(set_to_none=True)

    for batch_idx, pos in enumerate(train_positions):
        t_start = time.time()
        bi_t, bt_t = stream_batch(train_stream_x, train_stream_y, pos)
        t_pack = (time.time() - t_start) * 1000

        t_compute_start = time.time()
        profile_this = PROFILE_TIMING and (batch_idx % LOG_EVERY == 0)
        with autocast_ctx():
            if profile_this:
                logits, next_mamba, next_commit, next_rwkv, ti = model(
                    bi_t, mamba_states=mamba_states if STATE_PASSING else None,
                    commit_state=commit_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True, return_aux=False, profile_timing=True)
            else:
                logits, next_mamba, next_commit, next_rwkv = model(
                    bi_t, mamba_states=mamba_states if STATE_PASSING else None,
                    commit_state=commit_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True, return_aux=False)

            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), bt_t.reshape(-1))
            ham_loss = ce_loss.new_zeros(())
            aux_loss = ce_loss.new_zeros(())
            loss = ce_loss / GRAD_ACCUM_STEPS

        should_step = ((batch_idx + 1) % GRAD_ACCUM_STEPS == 0) or (batch_idx + 1 == n_batches)
        if USE_SCALER:
            scaler.scale(loss).backward()
            if should_step:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        else:
            loss.backward()
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                opt.step()
                opt.zero_grad(set_to_none=True)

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
            m_ref = unwrap_model(model)
            hebb_decays = [torch.sigmoid(blk.tm.hebb_decay_logit).item() for blk in m_ref.rwkv_blocks]
            hebb_gates = [torch.sigmoid(blk.tm.hebb_gate).item() for blk in m_ref.rwkv_blocks]
            ctx_decays = [torch.sigmoid(blk.tm.ctx_decay_logit).item() for blk in m_ref.rwkv_blocks]
            ovlp_strs = [torch.sigmoid(blk.tm.overlap_strength).item() for blk in m_ref.rwkv_blocks]
            avg_hd = sum(hebb_decays) / len(hebb_decays)
            avg_hg = sum(hebb_gates) / len(hebb_gates)
            avg_cd = sum(ctx_decays) / len(ctx_decays)
            avg_os = sum(ovlp_strs) / len(ovlp_strs)
            msg = (f"EP {ep+1} | Batch {batch_idx}/{n_batches} | "
                   f"CE: {ce_loss.item():.4f} | "
                   f"PPL: {math.exp(min(ce_loss.item(), 20)):.2f} | "
                   f"Hebb: d={avg_hd:.3f} g={avg_hg:.3f} | "
                   f"BOC: ctx={avg_cd:.3f} ovlp={avg_os:.3f} | "
                   f"{smp_s} smp/s")
            if profile_this:
                msg += (f" | raw: {ti['raw_ms']:.0f}ms | mamba: {ti['mamba_ms']:.0f}ms"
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

    print(f"EP {ep+1} | Train CE: {avg_ce:.4f} | "
          f"Val CE: {val_ce:.4f} | Val PPL: {math.exp(min(val_ce,20)):.2f} | Val BPC: {val_bpc:.4f}")

    ckpt_data = {
        "epoch": ep + 1,
        "model_state": unwrap_model(model).state_dict(),
        "optimizer_state": opt.state_dict(),
        "best_val": min(best_val, val_ce),
        "char2idx": char2idx,
        "config": {
            "seq_len": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "epochs": EPOCHS,
            "lr": LR,
            "raw_utf8_bits": RAW_UTF8_BITS,
            "n_rwkv_layers": N_RWKV_LAYERS,
            "raw_glim_dim": raw_glim_dim,
            "state_passing": STATE_PASSING,
            "hebb_key_dim": HEBB_KEY_DIM,
            "ctx_decay_init": CTX_DECAY_INIT,
            "overlap_strength_init": OVERLAP_STRENGTH_INIT,
        },
    }
    torch.save(ckpt_data, LATEST_SAVE_PATH)
    print(f"Latest checkpoint saved! ({LATEST_SAVE_PATH})")

    if val_ce < best_val:
        best_val = val_ce
        ckpt_data["best_val"] = best_val
        torch.save(ckpt_data, SAVE_PATH)
        print(f"Best checkpoint saved! ({SAVE_PATH})")

    quality = run_poetry_test(ep + 1)
    model.train()

best_bpc = best_val / math.log(2)
print(f"\n{'='*60}")
print('GLIM v20.0 Bit Overlap Similarity done!')
print(f"   Best Val CE: {best_val:.4f} | Best Val BPC: {best_bpc:.4f}")
print('   ────────────────────────────────')
print('   BPE baseline:  PPL 33.70')
print('   GLIM v18.0:    PPL 25.21 (EP2) — Hebbian (hidden-keyed)')
print(f"   GLIM v20.0:    Val BPC {best_bpc:.4f}  ★ Bit Overlap + GLIM-keyed Hebbian")
print(f"{'='*60}")
