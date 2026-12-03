# ============================================================
# GLIM v6.0 — 2단 분리 수술: Mamba(단어조립) + RWKV(문맥) + 한국어 지표
# ============================================================
#
# 수술 내용 (v5.0 대비):
# - syllable_mixer/SemanticBridge 제거
# - 하위 2층 Mamba: 글자→단어 조립 (selective scan으로 단어 경계 학습)
# - 상위 4층 RWKV: 단어 표현 위에서 문맥 예측
# - BPC 외 한국어 전용 지표 3종 추가
#
# 왜 2단 분리인가:
# BPE는 토크나이저가 "물방울"을 하나의 의미 토큰으로 만들어줌.
# GLIM은 "물","방","울" 3글자가 각각 음운 비트로 들어옴.
# → 모델이 (1)글자→단어 조립 + (2)단어→문장 예측을 동시에 해야 함
# → 하나의 backbone으로는 두 일을 못 함
# → Mamba가 (1)을, RWKV가 (2)를 전담
#
# Mamba가 하위에 적합한 이유:
# Selective scan이 "여기까지가 한 단어"를 입력 의존적으로 학습 가능.
# dt(시간 스텝)이 커지면 이전 정보 유지, 작아지면 리셋 → 단어 경계.
#
# 한국어 지표 3종:
# 1. 어절 유효율: 생성된 어절이 코퍼스에 존재하는 비율
# 2. 조사 정합률: 받침 유무에 맞는 조사 사용 비율
# 3. 평균 유효 구 길이: 연속 유효 어절의 평균 길이

import gc
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ★ 이전 실행 잔여 메모리 정리 (Colab 재실행 시 필수)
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
SAVE_PATH = '/content/drive/MyDrive/glim_v60_mamba_rwkv_best.pt'
LATEST_SAVE_PATH = '/content/drive/MyDrive/glim_v60_mamba_rwkv_latest.pt'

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
BATCH_SIZE = 256  # A100 40GB에서 512도 OOM → 256으로
EPOCHS = 5
LR = 8e-4
HIDDEN = 512
LIF_BETA = 0.85
CORPUS_CHARS = 50_000_000
HAMMING_ALPHA = 0.1

# 2단 분리 구조 설정
N_MAMBA_LAYERS = 2   # 하위: 단어 조립
N_RWKV_LAYERS = 4    # 상위: 문맥 예측
# Mamba SSM 하이퍼파라미터
D_STATE = 16          # SSM hidden state dimension
D_CONV = 4            # causal conv kernel size
EXPAND = 1            # 2→1: D_INNER 1024→512, OOM 방지. 단어조립엔 충분

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 8192
MAX_GRAD_NORM = 1.0
USE_COMPILE = False  # sequential loop 4개(LIF/SSM/RWKV/Bridge)라 compile 이득 없음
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


def has_jongsung(char):
    """받침 유무 판별"""
    if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
        return (ord(char) - 0xAC00) % 28 != 0
    return False


# ============================================================
# [SECTION 2] 3-PHASE BIT TABLES
# ============================================================
_PUNCT_INDEX = {
    '.': 1, ',': 2, '?': 3, '!': 4, '(': 5,
    ')': 6, ':': 7, '\u318d': 8, '-': 9, '"': 10, "'": 11,
}


def build_phase_tables(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}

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

    cho_dim = max_cho + 1
    jung_dim = max_jung + 4
    jong_dim = max_jong + 1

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

            bits = get_jamo_bits(cho)
            for j, b in enumerate(bits):
                cho_table[idx, j] = float(b)

            bits = get_jamo_bits(jung, is_vowel=True)
            for j, b in enumerate(bits):
                jung_table[idx, j] = float(b)
            dir_label = direction_multilabel(jung)
            for j, d in enumerate(dir_label):
                jung_table[idx, max_jung + j] = d

            if jong:
                jong_table[idx, 0] = 1.0
                bits = get_jamo_bits(jong)
                for j, b in enumerate(bits):
                    jong_table[idx, j + 1] = float(b)
        else:
            cho_table[idx, max_cho] = 1.0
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
# [SECTION 4A] 하위: MAMBA — 단어 조립기
# ============================================================
class SelectiveSSM(nn.Module):
    """Mamba 핵심: 입력 의존적 Selective State Space Model.

    dt가 크면 이전 상태 유지(단어 중간), dt가 작으면 리셋(단어 경계).
    이 메커니즘으로 "여기까지가 한 단어"를 학습.
    """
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
            dt_init = torch.exp(
                torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
            )
            inv_softplus = torch.log(torch.exp(dt_init) - 1.0)
            self.dt_proj.bias.copy_(inv_softplus)

    def forward(self, x, h_prev=None):
        """
        x: (B, L, D_INNER)
        h_prev: (B, D_INNER, D_STATE) or None
        returns: y (B, L, D_INNER), h_last (B, D_INNER, D_STATE)
        """
        batch, seq_len, d = x.shape

        # 전체 시퀀스에 대해 dt, B, C 계산 (2D projections — 가벼움)
        dt = F.softplus(self.dt_proj(x))   # (B, L, D_INNER)
        B_seq = self.B_proj(x)              # (B, L, D_STATE)
        C_seq = self.C_proj(x)              # (B, L, D_STATE)
        A = -torch.exp(self.A_log)          # (D_INNER, D_STATE)

        if h_prev is not None:
            h = h_prev
        else:
            h = torch.zeros(batch, d, self.d_state, device=x.device, dtype=x.dtype)

        # ★ 한 스텝씩 계산 — A_bar/B_bar 전체를 메모리에 안 잡음
        ys = []
        for t in range(seq_len):
            dt_t = dt[:, t].unsqueeze(-1)           # (B, D_INNER, 1)
            A_bar_t = torch.exp(dt_t * A)            # (B, D_INNER, D_STATE)
            B_bar_t = dt_t * B_seq[:, t].unsqueeze(-2)  # (B, D_INNER, D_STATE)

            h = A_bar_t * h + B_bar_t * x[:, t].unsqueeze(-1)
            y_t = torch.sum(h * C_seq[:, t].unsqueeze(-2), dim=-1)  # (B, D_INNER)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)
        y = y + self.D.unsqueeze(0).unsqueeze(0) * x
        return y, h


class MambaBlock(nn.Module):
    """Mamba Block: Conv1D + SelectiveSSM + Gating.

    하위 단어 조립기의 기본 단위.
    state = (conv_cache, ssm_h) — 청크 경계에서 conv 문맥도 이어감.
    """
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.d_conv = d_conv
        d_inner = dim * expand
        self.d_inner = d_inner

        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, d_inner * 2, bias=False)

        # padding=0: 수동 캐시로 causal 처리
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, d_conv,
            padding=0,
            groups=d_inner,
            bias=True,
        )

        self.ssm = SelectiveSSM(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, state=None, return_state=False):
        """
        x: (B, L, D)
        state: (conv_cache, ssm_h) or None
            conv_cache: (B, D_INNER, d_conv-1) — 이전 청크 마지막 입력
            ssm_h: (B, D_INNER, D_STATE) — SSM hidden state
        """
        residual = x
        seq_len = x.shape[1]
        x = self.norm(x)

        xz = self.in_proj(x)
        x_ssm, z = xz.chunk(2, dim=-1)

        # Conv1d with cache carry
        x_t = x_ssm.transpose(1, 2)  # (B, D_INNER, L)

        if state is not None:
            conv_cache, ssm_h = state
        else:
            conv_cache = None
            ssm_h = None

        # 이전 청크의 conv 캐시를 앞에 붙여서 causal conv
        if conv_cache is not None:
            x_t = torch.cat([conv_cache, x_t], dim=2)  # (B, D, cache+L)
        else:
            pad = torch.zeros(x_t.shape[0], x_t.shape[1], self.d_conv - 1,
                              device=x_t.device, dtype=x_t.dtype)
            x_t = torch.cat([pad, x_t], dim=2)

        # 다음 청크용 캐시 저장 (conv 입력의 마지막 d_conv-1 스텝)
        new_conv_cache = x_t[:, :, -(self.d_conv - 1):].detach()

        x_conv = self.conv1d(x_t)  # (B, D_INNER, L) — padding=0이므로 정확히 L개
        x_conv = x_conv.transpose(1, 2)  # (B, L, D_INNER)

        x_conv = F.silu(x_conv)
        y, h_last = self.ssm(x_conv, h_prev=ssm_h)

        y = y * F.silu(z)
        y = self.out_proj(y)
        y = self.dropout(y)

        out = residual + y
        if return_state:
            return out, (new_conv_cache, h_last)
        return out


# ============================================================
# [SECTION 4B] 상위: RWKV — 문맥 생성기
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
# [SECTION 4C] LEARNED PHASE POOLING — 초/중/종 위상 보존 결합
# ============================================================
class LearnedPhasePooling(nn.Module):
    """mean pooling 대신: 초/중/종 3개 위상을 concat→project.

    mean pooling은 초성에서 왔는지 종성에서 왔는지 구분을 없앰.
    이건 3개를 concat해서 linear로 합치니까 위상 정보가 보존됨.
    """
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim * 3, dim)
        self.ln = nn.LayerNorm(dim)

    def forward(self, phases):
        # phases: (B, S, 3, H)
        B, S, _, H = phases.shape
        concat = phases.reshape(B, S, 3 * H)
        return self.ln(self.proj(concat))


# ============================================================
# [SECTION 4D] WORD STATE BRIDGE — 단어 경계 감지 + 상태 리셋
# ============================================================
class WordStateBridge(nn.Module):
    """Mamba→RWKV 사이 브리지: 단어 경계에서 상태 리셋.

    경계 정렬: 공백의 **다음 글자**에서 리셋 (공백 자체가 아님).
    공백에서 리셋하면 공백 표현으로 새 단어를 시작하게 되므로,
    1칸 shift해서 "공백 다음 글자 = 새 단어 첫 글자"에서 리셋.

    bias는 +1.5로 soft하게 — 구/행 단위 연결을 끊지 않도록.
    """
    def __init__(self, dim):
        super().__init__()
        self.boundary_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 1),
        )
        self.state_gate = nn.Linear(dim * 2, dim)
        self.state_transform = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x, boundary_lookup=None, char_ids=None,
                ws_prev=None, last_was_boundary=None):
        """
        x: (B, S, H) — Mamba 출력
        boundary_lookup: (V,) bool tensor — vocab 중 경계 문자 = True
        char_ids: (B, S) — 경계 위치 힌트용
        ws_prev: (B, H) — 이전 청크의 마지막 word state
        last_was_boundary: (B, 1) — 이전 청크 마지막이 경계였는지
        returns: (output, ws_last, last_is_boundary)
        """
        B, S, H = x.shape

        boundary_logits = self.boundary_proj(x).squeeze(-1)  # (B, S)
        if char_ids is not None and boundary_lookup is not None:
            # lookup table 한 번으로 경계 마스크 생성 (no Python loop)
            boundary_mask = boundary_lookup[char_ids].float()  # (B, S)

            # ★ 1칸 shift: 경계 다음 글자에서 리셋
            shifted_mask = torch.zeros_like(boundary_mask)
            shifted_mask[:, 1:] = boundary_mask[:, :-1]
            if last_was_boundary is not None:
                shifted_mask[:, 0:1] = last_was_boundary
            boundary_logits = boundary_logits + 1.5 * shifted_mask
        boundary = torch.sigmoid(boundary_logits).unsqueeze(-1)  # (B, S, 1)

        out = []
        ws = ws_prev if ws_prev is not None else torch.zeros(B, H, device=x.device, dtype=x.dtype)
        for t in range(S):
            xt = x[:, t]
            gate = torch.sigmoid(self.state_gate(torch.cat([ws, xt], dim=-1)))
            new_ws = gate * self.state_transform(xt) + (1 - gate) * ws
            ws = boundary[:, t] * xt + (1 - boundary[:, t]) * new_ws
            out.append(ws)

        # 다음 청크용: 마지막 글자가 경계인지
        last_is_boundary = None
        if char_ids is not None and boundary_lookup is not None:
            last_is_boundary = boundary_lookup[char_ids[:, -1:]].float()  # (B, 1)

        return self.ln(torch.stack(out, dim=1)), ws, last_is_boundary


# ============================================================
# [SECTION 5] 2단 분리 모델
# ============================================================
class GLIM2StageLM(nn.Module):
    """GLIM v6.0: 2-Stage Architecture.

    파이프라인:
    글자 → 3-Phase LIF → LearnedPhasePooling (위상 보존)
    → Mamba (단어 조립) → WordStateBridge (경계 리셋)
    → RWKV (문맥 예측) → LM head
    """
    def __init__(self, vocab_size, cho_dim, jung_dim, jong_dim,
                 cho_table, jung_table, jong_table):
        super().__init__()

        self.register_buffer('cho_table', cho_table)
        self.register_buffer('jung_table', jung_table)
        self.register_buffer('jong_table', jong_table)

        # Phase별 비트 → hidden 투영
        self.fc_cho = nn.Linear(cho_dim, HIDDEN)
        self.fc_jung = nn.Linear(jung_dim, HIDDEN)
        self.fc_jong = nn.Linear(jong_dim, HIDDEN)

        # LIF 이벤트 누적
        self.lif = snn.Leaky(beta=LIF_BETA)

        # ★ Learned Phase Pooling (mean pooling 대체)
        self.phase_pool = LearnedPhasePooling(HIDDEN)

        # ★ Stage 1: Mamba 단어 조립기 (하위)
        self.mamba_blocks = nn.ModuleList([
            MambaBlock(HIDDEN, d_state=D_STATE, d_conv=D_CONV,
                       expand=EXPAND, dropout=0.1)
            for _ in range(N_MAMBA_LAYERS)
        ])

        # ★ Word State Bridge (Mamba→RWKV 사이)
        self.word_bridge = WordStateBridge(HIDDEN)

        # 경계 문자 lookup table (buffer — compile 친화적)
        _boundary_chars = {' ', '.', ',', '?', '!', '\n', ':', ';'}
        _idx2char = {v: k for k, v in char2idx.items()}
        boundary_lookup = torch.zeros(vocab_size, dtype=torch.bool)
        for idx in range(vocab_size):
            if _idx2char.get(idx, '') in _boundary_chars:
                boundary_lookup[idx] = True
        self.register_buffer('boundary_lookup', boundary_lookup)

        # ★ Stage 2: RWKV 문맥 생성기 (상위)
        self.rwkv_blocks = nn.ModuleList([
            RWKVBlock(HIDDEN) for _ in range(N_RWKV_LAYERS)
        ])

        # LM head
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, char_ids, mamba_states=None, bridge_state=None,
                rwkv_states=None, return_state=False, profile_timing=False):
        B, S = char_ids.shape

        timings = None
        if profile_timing:
            timings = {}
            def sync_now():
                if char_ids.device.type == 'cuda':
                    torch.cuda.synchronize()
            sync_now()
            t_phase0 = time.perf_counter()

        # Phase feature lookup
        cho_feat = self.cho_table[char_ids]
        jung_feat = self.jung_table[char_ids]
        jong_feat = self.jong_table[char_ids]

        cho_h = self.fc_cho(cho_feat)
        jung_h = self.fc_jung(jung_feat)
        jong_h = self.fc_jong(jong_feat)

        if profile_timing:
            sync_now()
            timings['phase_ms'] = (time.perf_counter() - t_phase0) * 1000.0
            t_lif0 = time.perf_counter()

        # Interleave + LIF
        x = torch.stack([cho_h, jung_h, jong_h], dim=2)
        x = x.reshape(B, S * 3, HIDDEN)

        mem = self.lif.init_leaky().to(device=x.device, dtype=x.dtype)
        mem_rec = torch.zeros(B, S * 3, HIDDEN, device=x.device, dtype=x.dtype)
        for t in range(S * 3):
            _, mem = self.lif(x[:, t], mem)
            mem_rec[:, t] = mem

        # ★ Learned Phase Pooling (mean pooling 대체)
        phases = mem_rec.reshape(B, S, 3, HIDDEN)  # 초/중/종 위상 보존
        states = self.phase_pool(phases)

        if profile_timing:
            sync_now()
            timings['lif_ms'] = (time.perf_counter() - t_lif0) * 1000.0
            t_mamba0 = time.perf_counter()

        # ★ Stage 1: Mamba 단어 조립
        if mamba_states is None:
            mamba_states = [None] * N_MAMBA_LAYERS

        next_mamba_states = []
        for block, ms in zip(self.mamba_blocks, mamba_states):
            states, block_state = block(states, state=ms, return_state=True)
            next_mamba_states.append(block_state)

        if profile_timing:
            sync_now()
            timings['mamba_ms'] = (time.perf_counter() - t_mamba0) * 1000.0
            t_bridge0 = time.perf_counter()

        # ★ Word State Bridge: 단어/구/행 경계 감지 + 상태 리셋
        ws_prev = bridge_state[0] if bridge_state is not None else None
        last_was_bd = bridge_state[1] if bridge_state is not None else None
        states, ws_last, last_is_bd = self.word_bridge(
            states, boundary_lookup=self.boundary_lookup,
            char_ids=char_ids, ws_prev=ws_prev, last_was_boundary=last_was_bd,
        )
        new_bridge_state = (ws_last, last_is_bd)

        if profile_timing:
            sync_now()
            timings['bridge_ms'] = (time.perf_counter() - t_bridge0) * 1000.0
            t_rwkv0 = time.perf_counter()

        # ★ Stage 2: RWKV 문맥 예측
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
            timings['forward_ms'] = (
                timings['phase_ms'] + timings['lif_ms']
                + timings['mamba_ms'] + timings['bridge_ms']
                + timings['rwkv_ms'] + timings['head_ms']
            )

        if return_state:
            if profile_timing:
                return logits, next_mamba_states, new_bridge_state, next_rwkv_states, timings
            return logits, next_mamba_states, new_bridge_state, next_rwkv_states
        if profile_timing:
            return logits, timings
        return logits


def unwrap_model(m):
    return m._orig_mod if hasattr(m, '_orig_mod') else m


def detach_mamba_states(states):
    if states is None:
        return None
    detached = []
    for s in states:
        if s is None:
            detached.append(None)
        else:
            conv_cache, ssm_h = s
            detached.append((conv_cache.detach(), ssm_h.detach()))
    return detached


def detach_bridge_state(state):
    if state is None:
        return None
    ws, last_space = state
    return (ws.detach(), last_space.detach() if last_space is not None else None)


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

# ★ 어절 사전 구축 (코퍼스 재현율 측정용)
# 주의: 같은 코퍼스 표면형 기준이라 "한국어 품질"이 아닌 "암기율"에 가까움.
# 진짜 품질 지표는 조사 정합률 + 시 직접 비교로 판단할 것.
print("📚 어절 사전 구축 중 (코퍼스 재현율용)...")
_eojeol_set = set(text.split())
print(f"📚 어절 사전: {len(_eojeol_set):,}개 고유 어절 (코퍼스 표면형)")

print(f"📖 Corpus: {len(text):,} chars ({len(text)/1_000_000:.1f}M) | Vocab: {len(char2idx):,}")
print(f"📊 Train streams: {train_stream_x.shape[0]:,} x {train_stream_x.shape[1]:,} | Val streams: {val_stream_x.shape[0]:,} x {val_stream_x.shape[1]:,}")
print(f"📊 Train chunks/EP: {len(train_positions):,} | Val chunks: {len(val_positions):,}")

# ★ 더 이상 안 쓰는 대형 객체 해제 (text 50M chars, text_ids 400MB)
del text, text_ids_np, train_ids_np, val_ids_np
gc.collect()


# ============================================================
# [SECTION 8] 한국어 품질 지표
# ============================================================
# 조사 규칙: 받침 있으면 이/을/은, 없으면 가/를/는
_JOSA_PAIRS = [
    ('이', '가'),   # 주격
    ('을', '를'),   # 목적격
    ('은', '는'),   # 보조사
]
_BATCHIM_JOSA = {'이', '을', '은'}
_NO_BATCHIM_JOSA = {'가', '를', '는'}


def evaluate_korean_quality(generated_text):
    """생성 텍스트 품질 측정.

    Returns:
        dict with:
        - corpus_recall: 코퍼스 재현율 (암기율에 가까움, 참고용)
        - josa_accuracy: 조사 정합률 (받침 규칙 — 진짜 문법 지표)
        - avg_valid_run: 평균 유효 구 길이 (연속 재현 어절, 참고용)
    """
    eojeols = generated_text.split()
    if not eojeols:
        return {'corpus_recall': 0.0, 'josa_accuracy': 0.0, 'avg_valid_run': 0.0}

    # 1. 코퍼스 재현율 (암기율 — 참고용)
    valid_count = sum(1 for e in eojeols if e in _eojeol_set)
    corpus_recall = valid_count / len(eojeols)

    # 2. 조사 정합률
    josa_correct = 0
    josa_total = 0
    for eojeol in eojeols:
        if len(eojeol) < 2:
            continue
        last_char = eojeol[-1]
        prev_char = eojeol[-2]
        # 어절 끝이 조사인 경우 체크
        if last_char in _BATCHIM_JOSA or last_char in _NO_BATCHIM_JOSA:
            if not ('\uAC00' <= prev_char <= '\uD7A3'):
                continue
            josa_total += 1
            prev_has_jong = has_jongsung(prev_char)
            if prev_has_jong and last_char in _BATCHIM_JOSA:
                josa_correct += 1
            elif not prev_has_jong and last_char in _NO_BATCHIM_JOSA:
                josa_correct += 1
    josa_accuracy = josa_correct / max(josa_total, 1)

    # 3. 평균 유효 구 길이 (연속 재현 어절)
    runs = []
    current_run = 0
    for e in eojeols:
        if e in _eojeol_set:
            current_run += 1
        else:
            if current_run > 0:
                runs.append(current_run)
            current_run = 0
    if current_run > 0:
        runs.append(current_run)
    avg_valid_run = sum(runs) / max(len(runs), 1) if runs else 0.0

    return {
        'corpus_recall': corpus_recall,
        'josa_accuracy': josa_accuracy,
        'avg_valid_run': avg_valid_run,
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
    chosen = ids[torch.multinomial(probs, 1)].item()
    return idx2char_global.get(chosen, ' ')


@torch.no_grad()
def prime_generation(prompt):
    prompt_ids = [char2idx.get(c, 0) for c in prompt]
    if not prompt_ids:
        return None, None, None, None

    mamba_states = None
    bridge_state = None
    rwkv_states = None
    last_logits = None
    model_ref = unwrap_model(model)

    for start in range(0, len(prompt_ids), SEQ_LEN):
        chunk = prompt_ids[start:start + SEQ_LEN]
        char_ids = torch.tensor([chunk], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, mamba_states, bridge_state, rwkv_states = model_ref(
                char_ids,
                mamba_states=mamba_states if STATE_PASSING else None,
                bridge_state=bridge_state if STATE_PASSING else None,
                rwkv_states=rwkv_states if STATE_PASSING else None,
                return_state=True,
            )
        if STATE_PASSING:
            mamba_states = detach_mamba_states(mamba_states)
            bridge_state = detach_bridge_state(bridge_state)
            rwkv_states = detach_rwkv_states(rwkv_states)

    return last_logits, mamba_states, bridge_state, rwkv_states


@torch.no_grad()
def generate_text(prompt, max_new=GEN_MAX_NEW_TOKENS,
                  temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    result = prompt
    model_ref = unwrap_model(model)
    last_logits, mamba_states, bridge_state, rwkv_states = prime_generation(prompt)

    if last_logits is None:
        seed_ids = torch.tensor([[char2idx.get(' ', 0)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, mamba_states, bridge_state, rwkv_states = model_ref(
                seed_ids, mamba_states=None, bridge_state=None,
                rwkv_states=None, return_state=True)

    for _ in range(max_new):
        next_char = sample_from_logits(
            last_logits[0, -1].float(),
            temperature=temperature,
            top_k=top_k,
        )
        result += next_char
        next_ids = torch.tensor([[char2idx.get(next_char, 0)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, mamba_states, bridge_state, rwkv_states = model_ref(
                next_ids,
                mamba_states=mamba_states if STATE_PASSING else None,
                bridge_state=bridge_state if STATE_PASSING else None,
                rwkv_states=rwkv_states if STATE_PASSING else None,
                return_state=True,
            )
        if STATE_PASSING:
            mamba_states = detach_mamba_states(mamba_states)
            bridge_state = detach_bridge_state(bridge_state)
            rwkv_states = detach_rwkv_states(rwkv_states)
    return result


def run_poetry_test(ep_num):
    unwrap_model(model).eval()
    print(f"\n{'='*60}")
    print(f"📝 EP {ep_num} — 시 생성 테스트 (GLIM v6.0 Mamba+RWKV 2-Stage)")
    print(f"{'='*60}")

    all_metrics = []
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] 프롬프트: {prompt}")
        print('-' * 40)
        gen = generate_text(prompt)
        print(gen)

        # 한국어 지표 측정 (프롬프트 제외한 생성 부분만)
        generated_part = gen[len(prompt):]
        metrics = evaluate_korean_quality(generated_part)
        all_metrics.append(metrics)
        print(f"  📊 코퍼스재현: {metrics['corpus_recall']:.1%} | "
              f"조사정합: {metrics['josa_accuracy']:.1%} | "
              f"유효구길이: {metrics['avg_valid_run']:.1f}")

    # 전체 평균
    avg_recall = sum(m['corpus_recall'] for m in all_metrics) / len(all_metrics)
    avg_josa = sum(m['josa_accuracy'] for m in all_metrics) / len(all_metrics)
    avg_run = sum(m['avg_valid_run'] for m in all_metrics) / len(all_metrics)
    print(f"\n📊 EP {ep_num} 평균 — 코퍼스재현: {avg_recall:.1%}(참고) | "
          f"조사정합: {avg_josa:.1%}(핵심) | 유효구길이: {avg_run:.1f}")
    print(f"✅ EP {ep_num} 시 생성 완료!")

    return {'corpus_recall': avg_recall, 'josa_accuracy': avg_josa,
            'avg_valid_run': avg_run}


# ============================================================
# [SECTION 10] TRAINING
# ============================================================
def evaluate_stream(stream_x, stream_y, positions, max_chunks=None):
    total_loss = 0.0
    count = 0
    mamba_states = None
    bridge_state = None
    rwkv_states = None
    model_ref = unwrap_model(model)

    with torch.no_grad():
        for chunk_idx, pos in enumerate(positions):
            if max_chunks is not None and chunk_idx >= max_chunks:
                break
            bi_t, bt_t = stream_batch(stream_x, stream_y, pos)
            with autocast_ctx():
                logits, mamba_states, bridge_state, rwkv_states = model_ref(
                    bi_t,
                    mamba_states=mamba_states if STATE_PASSING else None,
                    bridge_state=bridge_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True,
                )
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), bt_t.reshape(-1)
                )
            if STATE_PASSING:
                mamba_states = detach_mamba_states(mamba_states)
                bridge_state = detach_bridge_state(bridge_state)
                rwkv_states = detach_rwkv_states(rwkv_states)
            total_loss += loss.item()
            count += 1

    return total_loss / max(count, 1)


model = GLIM2StageLM(
    vocab_size=len(char2idx),
    cho_dim=cho_dim,
    jung_dim=jung_dim,
    jong_dim=jong_dim,
    cho_table=cho_table,
    jung_table=jung_table,
    jong_table=jong_table,
).to(DEVICE)

opt = torch.optim.Adam(model.parameters(), lr=LR)

if USE_COMPILE and hasattr(torch, 'compile'):
    model = torch.compile(model)

n_batches = len(train_positions)

total_params = sum(p.numel() for p in unwrap_model(model).parameters())
mamba_params = sum(
    p.numel() for block in unwrap_model(model).mamba_blocks for p in block.parameters()
)
bridge_params = sum(p.numel() for p in unwrap_model(model).word_bridge.parameters())
pool_params = sum(p.numel() for p in unwrap_model(model).phase_pool.parameters())
rwkv_params = sum(
    p.numel() for block in unwrap_model(model).rwkv_blocks for p in block.parameters()
)
print(f"\n🚀 GLIM v6.0 — 2-Stage: Mamba(단어조립) + WordBridge + RWKV(문맥)")
print(f"   Total Params: {total_params:,}")
print(f"   PhasePool:     {pool_params:,} (learned 초/중/종 결합)")
print(f"   Stage 1 Mamba: {mamba_params:,} ({N_MAMBA_LAYERS}층, conv cache carry)")
print(f"   WordBridge:    {bridge_params:,} (단어 경계 감지+리셋)")
print(f"   Stage 2 RWKV:  {rwkv_params:,} ({N_RWKV_LAYERS}층)")
print(f"   Mamba: D_STATE={D_STATE}, D_CONV={D_CONV}, EXPAND={EXPAND}")
print(f"   SEQ_LEN: {SEQ_LEN} | LIF steps: {SEQ_LEN * 3} | State Passing: {STATE_PASSING}")
print(f"   BATCH: {BATCH_SIZE} | LR: {LR} | HIDDEN: {HIDDEN}")
print(f"   Batches/EP: {n_batches:,}")
print(f"   HAMMING_ALPHA: {HAMMING_ALPHA}")
print(f"   비교 기준: BPE baseline Val BPC 2.7596 (EP1, 50M)")
print(f"   비교 기준: GLIM v4.3  Val BPC 2.7960 (EP5, 50M)")
print(f"   비교 기준: GLIM v5.0  Val BPC 3.0421 (EP5, 50M)\n")

EPOCHS = 1  # EP1 시쓰기만 확인
best_val = float('inf')

for ep in range(EPOCHS):
    model.train()
    total_ce = 0.0
    total_ham = 0.0
    count = 0
    mamba_states = None
    bridge_state = None
    rwkv_states = None

    for batch_idx, pos in enumerate(train_positions):
        t_start = time.time()
        bi_t, bt_t = stream_batch(train_stream_x, train_stream_y, pos)
        t_pack = (time.time() - t_start) * 1000

        t_compute_start = time.time()
        profile_this_step = PROFILE_TIMING and (batch_idx % LOG_EVERY == 0)
        with autocast_ctx():
            if profile_this_step:
                logits, next_mamba, next_bridge, next_rwkv, timing_info = model(
                    bi_t,
                    mamba_states=mamba_states if STATE_PASSING else None,
                    bridge_state=bridge_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True,
                    profile_timing=True,
                )
            else:
                logits, next_mamba, next_bridge, next_rwkv = model(
                    bi_t,
                    mamba_states=mamba_states if STATE_PASSING else None,
                    bridge_state=bridge_state if STATE_PASSING else None,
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
            mamba_states = detach_mamba_states(next_mamba)
            bridge_state = detach_bridge_state(next_bridge)
            rwkv_states = detach_rwkv_states(next_rwkv)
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
                    f" | mamba: {timing_info['mamba_ms']:.0f}ms"
                    f" | bridge: {timing_info['bridge_ms']:.0f}ms"
                    f" | rwkv: {timing_info['rwkv_ms']:.0f}ms"
                    f" | head: {timing_info['head_ms']:.0f}ms"
                )
            print(msg)

        if batch_idx > 0 and batch_idx % MINI_VAL_EVERY == 0:
            model.eval()
            mini_ce = evaluate_stream(
                val_stream_x, val_stream_y, val_positions,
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

    if avg_val_ce < best_val:
        best_val = avg_val_ce

    quality = run_poetry_test(ep + 1)
    model.train()

best_bpc = best_val / math.log(2)
print(f"\n{'='*60}")
print('🏆 GLIM v6.0 2-Stage (Mamba+RWKV) 완료!')
print(f"   Best Val CE: {best_val:.4f} | Best Val BPC: {best_bpc:.4f}")
print('   ────────────────────────────────')
print('   BPE baseline:  Val BPC 2.7596')
print('   GLIM v3.0:     Val BPC 3.2375')
print('   GLIM v4.3:     Val BPC 2.7960')
print('   GLIM v5.0:     Val BPC 3.0421')
print(f"   GLIM v6.0:     Val BPC {best_bpc:.4f}")
print(f"{'='*60}")
