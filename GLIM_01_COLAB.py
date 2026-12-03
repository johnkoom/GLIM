# ============================================================
# GLIM Spiking LM v3.0 Phase 5 — Direction Channels + Structure Aux Loss
# Base: Phase 4 + GLIM structure reconstruction heads
# ============================================================
#
# Why Phase 5 exists:
# 1. Phase 4 tests whether explicit vowel direction channels help at the input.
# 2. But input structure alone may still get washed out inside hidden states.
# 3. Phase 5 therefore adds auxiliary heads that force the model to retain
#    reconstructable GLIM structure while still solving the LM objective.
#
# Phase 5 changes:
# - Keep Phase 4 direction channels intact.
# - Add auxiliary heads for:
#   * cho class
#   * jung class
#   * jong class
#   * vowel direction class
#   * compound jong flag
# - Train with:
#   LM CE + Hamming penalty + weighted auxiliary structure losses
#
# Design goal:
# - Test whether "hidden state must preserve GLIM structure" is a stronger lever
#   than feature injection alone.
#
# This file is intentionally verbose in comments so Claude/Codex can
# read it later and immediately see what changed and why.

import csv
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
    print("⚠️ google.colab unavailable; skipping Drive mount.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ── 설정 ──
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
SAVE_PATH = '/content/drive/MyDrive/glim_spiking_lm_train_eval_diag.pt'
LATEST_SAVE_PATH = '/content/drive/MyDrive/glim_spiking_lm_train_eval_latest.pt'
# 이전 체크포인트 (구조 변경으로 호환 안 됨, fresh start)
# LOAD_PATHS = []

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

def to_device_tensor(x_np, *, dtype=None):
    t = torch.from_numpy(x_np)
    if PIN_MEMORY:
        t = t.pin_memory()
        return t.to(DEVICE, dtype=dtype, non_blocking=True)
    return t.to(DEVICE, dtype=dtype)
SEQ_LEN = 64
BATCH_SIZE = 1024
EPOCHS = 1
LR = 8e-4
HIDDEN = 512
N_LAYERS = 6
LIF_BETA = 0.85
CORPUS_CHARS = 50_000_000
MAX_SPIKE = 512
HAMMING_ALPHA = 0.1
LEGACY_INPUT_DIM = 7

# Legacy 4D feature is kept so Phase 2 checkpoint can load as-is.
GAHWOEK_DIM = 4

# New Phase 3 richer feature bank.
# [cho_group, cho_level, cho_double, jong_present,
#  jong_group, jong_level, jong_is_compound, jong_parts]
GAHWOEK_PLUS_DIM = 8

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 8192
EARLY_STOP_MINI_PATIENCE = 6
MAX_GRAD_NORM = 1.0
USE_COMPILE = True
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40
REFERENCE_BASELINE_BPC = 3.3925
PROMPTS = [
    "봄비가 내리는 저녁,",
    "창문에 맺힌 물방울이",
    "서울의 새벽 지하철은",
    "너 없는 방 안에서",
]

# Auxiliary structure-loss weights — DISABLED (구조 정보는 GLIM 비트에 이미 내재)
# aux loss가 0.0004까지 떨어짐 = 모델이 단번에 파악 = 학습 불필요, 설정으로 처리
AUX_ENABLED = False

print(f"🔧 Device: {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# ============================================================
# [SECTION 1] GLIM ENCODER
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

# Phase 4:
# keep a symbolic vowel event table so direction bits survive as explicit events
# in the spike stream instead of being folded into generic 2-bit parsing.
VOWEL_EVENT_TABLE = {
    'ㅏ':  ['Y', 'RIGHT'],
    'ㅐ':  ['Y', 'RIGHT', 'Y'],
    'ㅑ':  ['Y', 'RIGHT', 'Y', 'RIGHT'],
    'ㅒ':  ['Y', 'RIGHT', 'Y', 'RIGHT', 'Y'],
    'ㅓ':  ['Y', 'LEFT'],
    'ㅔ':  ['Y', 'LEFT', 'Y'],
    'ㅕ':  ['Y', 'LEFT', 'Y', 'LEFT'],
    'ㅖ':  ['Y', 'LEFT', 'Y', 'LEFT', 'Y'],
    'ㅗ':  ['X', 'UP'],
    'ㅘ':  ['X', 'UP', 'Y', 'RIGHT'],
    'ㅙ':  ['X', 'UP', 'Y', 'RIGHT', 'Y'],
    'ㅚ':  ['X', 'UP', 'Y'],
    'ㅛ':  ['X', 'UP', 'X', 'UP'],
    'ㅜ':  ['X', 'DOWN'],
    'ㅝ':  ['X', 'DOWN', 'Y', 'LEFT'],
    'ㅞ':  ['X', 'DOWN', 'Y', 'LEFT', 'Y'],
    'ㅟ':  ['X', 'DOWN', 'Y'],
    'ㅠ':  ['X', 'DOWN', 'X', 'DOWN'],
    'ㅡ':  ['X'],
    'ㅢ':  ['X', 'Y'],
    'ㅣ':  ['Y'],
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

# Compound jong is also needed in gahwoek features.
COMPOUND_JONG_PARTS = {
    'ㄳ': ('ㄱ', 'ㅅ'),
    'ㄵ': ('ㄴ', 'ㅈ'),
    'ㄶ': ('ㄴ', 'ㅎ'),
    'ㄺ': ('ㄹ', 'ㄱ'),
    'ㄻ': ('ㄹ', 'ㅁ'),
    'ㄼ': ('ㄹ', 'ㅂ'),
    'ㄽ': ('ㄹ', 'ㅅ'),
    'ㄾ': ('ㄹ', 'ㅌ'),
    'ㄿ': ('ㄹ', 'ㅍ'),
    'ㅀ': ('ㄹ', 'ㅎ'),
    'ㅄ': ('ㅂ', 'ㅅ'),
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


def get_jamo_bits(jamo, is_vowel=False):
    if is_vowel:
        return VOWEL_BITS.get(jamo, '')
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return ''


# ============================================================
# [SECTION 2] GLIM HAMMING + 가획 FEATURES
# ============================================================
def char_to_glim_bits(char):
    """Phase 3 fix:
    Compound jong was silently dropped in Phase 1/2 Colab files.
    This helper now restores the full bit string.
    """
    if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
        result = decompose_syllable(char)
        if not result:
            return ''
        cho, jung, jong = result
        bits = ''
        bits += get_jamo_bits(cho)
        bits += get_jamo_bits(jung, is_vowel=True)
        if jong:
            bits += get_jamo_bits(jong)
        return bits
    return ''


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


GAHWOEK = {
    'ㄱ': (0, 0), 'ㅋ': (0, 1), 'ㄲ': (0, 2),
    'ㄴ': (1, 0), 'ㄷ': (1, 1), 'ㅌ': (1, 2), 'ㄸ': (1, 3),
    'ㅁ': (2, 0), 'ㅂ': (2, 1), 'ㅍ': (2, 2), 'ㅃ': (2, 3),
    'ㅅ': (3, 0), 'ㅈ': (3, 1), 'ㅊ': (3, 2), 'ㅉ': (3, 3), 'ㅆ': (3, 4),
    'ㅇ': (4, 0), 'ㅎ': (4, 1),
    'ㄹ': (5, 0),
}


def build_gahwoek_features_legacy(char2idx):
    """Phase 2-compatible 4D feature bank.

    We intentionally keep this identical in shape/meaning so the Phase 2
    checkpoint can load the trained `gahwoek_proj` weights without drama.
    """
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    feat = torch.zeros(V, GAHWOEK_DIM, dtype=torch.float32)
    for idx in range(V):
        char = idx2char.get(idx, '')
        if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
            result = decompose_syllable(char)
            if result:
                cho, jung, jong = result
                if cho in GAHWOEK:
                    g, l = GAHWOEK[cho]
                    feat[idx, 0] = g / 5.0
                    feat[idx, 1] = l / 4.0
                if jong and jong in GAHWOEK:
                    g, l = GAHWOEK[jong]
                    feat[idx, 2] = g / 5.0
                    feat[idx, 3] = l / 4.0
    print(f"🔤 Legacy gahwoek features built! V={V}, dim={GAHWOEK_DIM}")
    return feat


def _encode_gahwoek_jong(jong):
    if not jong:
        return 0.0, 0.0, 0.0, 0.0

    if jong in GAHWOEK:
        g, l = GAHWOEK[jong]
        return g / 5.0, l / 4.0, 0.0, 0.5

    if jong in COMPOUND_JONG_PARTS:
        parts = COMPOUND_JONG_PARTS[jong]
        g_vals = []
        l_vals = []
        for part in parts:
            if part in GAHWOEK:
                g, l = GAHWOEK[part]
                g_vals.append(g / 5.0)
                l_vals.append(l / 4.0)
        if g_vals:
            return sum(g_vals) / len(g_vals), sum(l_vals) / len(l_vals), 1.0, len(parts) / 2.0
        return 0.0, 0.0, 1.0, len(parts) / 2.0

    return 0.0, 0.0, 0.0, 1.0


def build_gahwoek_plus_features(char2idx):
    """Phase 3 richer structural feature bank.

    New dimensions:
    0: cho_group
    1: cho_level
    2: cho_is_double
    3: jong_present
    4: jong_group
    5: jong_level
    6: jong_is_compound
    7: jong_parts_count (0.0 / 0.5 / 1.0)

    Why:
    - separates "no jong" from "jong=ㄱ"
    - keeps simple vs compound final consonant distinct
    - gives the FiLM branch more structure than raw 4D normalized numbers
    """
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

    print(f"🧬 Phase 3 gahwoek+ features built! V={V}, dim={GAHWOEK_PLUS_DIM}")
    return feat


# ============================================================
# [SECTION 2B] AUXILIARY STRUCTURE LABELS
# ============================================================
#
# These lookup tables let Phase 5 ask:
# "Can the hidden state still tell us what GLIM structure the current input char had?"
#
# Labels are defined over the input character at each sequence position
# (not the next-token target).

# Cho classes: 0=OTHER, 1..19=actual cho
N_CHO_AUX = 1 + len(CHOSUNG_LIST)

# Jung classes: 0=OTHER, 1..21=actual jung
N_JUNG_AUX = 1 + len(JUNGSUNG_LIST)

# Jong classes:
# 0=OTHER(non-hangul), 1=NONE(hangul but no jong), 2..28=actual jong 1..27
N_JONG_AUX = 2 + (len(JONGSUNG_LIST) - 1)

# Direction: multilabel [UP, DOWN, LEFT, RIGHT] (4-dim float)
N_DIR_AUX = 4  # multilabel BCE


def direction_multilabel(jung):
    up    = 1.0 if jung in {'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ'} else 0.0
    down  = 1.0 if jung in {'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ'} else 0.0
    left  = 1.0 if jung in {'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅝ', 'ㅞ'} else 0.0
    right = 1.0 if jung in {'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅘ', 'ㅙ'} else 0.0
    return [up, down, left, right]


def build_structure_label_tables(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}

    cho_table = torch.zeros(V, dtype=torch.long)
    jung_table = torch.zeros(V, dtype=torch.long)
    jong_table = torch.zeros(V, dtype=torch.long)
    dir_table = torch.zeros(V, N_DIR_AUX, dtype=torch.float32)
    compound_table = torch.zeros(V, dtype=torch.float32)

    for idx in range(V):
        char = idx2char.get(idx, '')
        if not (len(char) == 1 and '\uAC00' <= char <= '\uD7A3'):
            continue

        result = decompose_syllable(char)
        if not result:
            continue

        cho, jung, jong = result

        cho_table[idx] = CHO_TO_INDEX[cho] + 1
        jung_table[idx] = JUNG_TO_INDEX[jung] + 1
        dir_table[idx] = torch.tensor(direction_multilabel(jung), dtype=torch.float32)

        if jong:
            jong_table[idx] = JONG_TO_INDEX[jong] + 1
            if jong in COMPOUND_JONG_PARTS:
                compound_table[idx] = 1.0
        else:
            jong_table[idx] = 1

    print("🧱 Phase 5 structure label tables built!")
    return cho_table, jung_table, jong_table, dir_table, compound_table


# ============================================================
# [SECTION 3] SPIKING UTILS
# ============================================================
#
# Important:
# The first 7 channels keep the exact same order as Phase 3 so old checkpoints
# can be partially reused:
#   0:X 1:Y 2:O 3:CHO 4:JUNG 5:JONG 6:NON_HANGUL
#
# Phase 4 adds direction channels at the end:
#   7:UP 8:DOWN 9:LEFT 10:RIGHT
N_INPUT = 11
CH_X, CH_Y, CH_O = 0, 1, 2
CH_CHO, CH_JUNG, CH_JONG = 3, 4, 5
CH_NON_HANGUL = 6
CH_UP, CH_DOWN, CH_LEFT, CH_RIGHT = 7, 8, 9, 10

# ============================================================
# [비한글 문자 spike pattern — 인덱스 비트 방식]
# ============================================================
# CH_NON_HANGUL = 비한글 플래그 (한글에서는 절대 안 켜짐)
# 나머지 10채널을 고유 인덱스의 이진수로 표현
#   → 최대 1024가지 비한글 문자 구분 가능, 임의성 없음
# 비트 채널 순서 (LSB → MSB):
#   bit0=CH_X, bit1=CH_Y, bit2=CH_O,
#   bit3=CH_CHO, bit4=CH_JUNG, bit5=CH_JONG,
#   bit6=CH_UP, bit7=CH_DOWN, bit8=CH_LEFT, bit9=CH_RIGHT
# 인덱스 0 = 미정의 비한글 (CH_NON_HANGUL만 켜짐)
# ============================================================
_PUNCT_BIT_CHANNELS = [
    CH_X, CH_Y, CH_O,
    CH_CHO, CH_JUNG, CH_JONG,
    CH_UP, CH_DOWN, CH_LEFT, CH_RIGHT,
]
_PUNCT_INDEX = {
    '.':      1,
    ',':      2,
    '?':      3,
    '!':      4,
    '(':      5,
    ')':      6,
    ':':      7,
    '\u318d': 8,   # ㆍ 중간점
    '-':      9,
    '"':      10,
    "'":      11,
}


def glim_bits_to_elements(bits_str):
    elements = []
    i = 0
    while i < len(bits_str):
        if bits_str[i] == '0':
            elements.append('0')
            i += 1
        elif i + 1 < len(bits_str):
            elements.append('1x' if bits_str[i:i + 2] == '10' else '1y')
            i += 2
        else:
            i += 1
    return elements


def apply_event_to_spike(spike, event):
    if event == 'X':
        spike[CH_X] = 1.0
    elif event == 'Y':
        spike[CH_Y] = 1.0
    elif event == 'O':
        spike[CH_O] = 1.0
    elif event == 'UP':
        spike[CH_UP] = 1.0
    elif event == 'DOWN':
        spike[CH_DOWN] = 1.0
    elif event == 'LEFT':
        spike[CH_LEFT] = 1.0
    elif event == 'RIGHT':
        spike[CH_RIGHT] = 1.0


def char_to_spike_train(char):
    """Phase 4 fix:
    - compound jong still survives end-to-end
    - vowel direction bits now become explicit spike channels
    """
    if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
        result = decompose_syllable(char)
        if not result:
            return np.zeros((1, N_INPUT), dtype=np.float32)

        cho, jung, jong = result
        spikes = []

        # Keep the original GLIM time order:
        # 초성 -> 중성 -> 종성
        #
        # Phase 4 only changes how the vowel is represented
        # (explicit direction channels), not the temporal order itself.

        # 1) 초성 path: same as before, using X/Y/O structural events.
        for jamo, pos_channel in [(cho, CH_CHO)]:
            if not jamo:
                continue

            bits = get_jamo_bits(jamo, is_vowel=False)
            if not bits:
                continue

            for elem in glim_bits_to_elements(bits):
                s = np.zeros(N_INPUT, dtype=np.float32)
                s[pos_channel] = 1.0
                if elem == '1x':
                    apply_event_to_spike(s, 'X')
                elif elem == '1y':
                    apply_event_to_spike(s, 'Y')
                elif elem == '0':
                    apply_event_to_spike(s, 'O')
                spikes.append(s)

        # 2) 중성 path: explicit direction preservation.
        if jung:
            for event in VOWEL_EVENT_TABLE.get(jung, []):
                s = np.zeros(N_INPUT, dtype=np.float32)
                s[CH_JUNG] = 1.0
                apply_event_to_spike(s, event)
                spikes.append(s)

        # 3) 종성 path: same as before, using X/Y/O structural events.
        for jamo, pos_channel in [(jong, CH_JONG)]:
            if not jamo:
                continue

            bits = get_jamo_bits(jamo, is_vowel=False)
            if not bits:
                continue

            for elem in glim_bits_to_elements(bits):
                s = np.zeros(N_INPUT, dtype=np.float32)
                s[pos_channel] = 1.0
                if elem == '1x':
                    apply_event_to_spike(s, 'X')
                elif elem == '1y':
                    apply_event_to_spike(s, 'Y')
                elif elem == '0':
                    apply_event_to_spike(s, 'O')
                spikes.append(s)

        if spikes:
            return np.array(spikes, dtype=np.float32)

    special = np.zeros((1, N_INPUT), dtype=np.float32)
    special[0, CH_NON_HANGUL] = 1.0
    idx = _PUNCT_INDEX.get(char, 0)
    for bit, ch in enumerate(_PUNCT_BIT_CHANNELS):
        if idx & (1 << bit):
            special[0, ch] = 1.0
    return special


def build_spike_batch(seq_list, cache, max_steps):
    """Build spike tensors plus a validity mask.

    In Phase 2, if a sequence ever overflowed MAX_SPIKE, the tail positions
    could silently share the same last boundary state. It seems rare, but when
    it happens the loss target is dirty. Phase 3 marks those positions invalid.
    """
    B, S = len(seq_list), len(seq_list[0])
    spk = np.zeros((B, max_steps, N_INPUT), dtype=np.float32)
    bnd = np.zeros((B, S), dtype=np.int64)
    valid = np.ones((B, S), dtype=np.float32)

    for b, seq in enumerate(seq_list):
        pos = 0
        for ci, ch in enumerate(seq):
            train = cache.get(ch, cache['<UNK>'])
            raw_end = pos + train.shape[0]

            if raw_end > max_steps:
                remain = max_steps - pos
                if remain > 0:
                    spk[b, pos:max_steps] = train[:remain]
                bnd[b, ci:] = max_steps - 1
                valid[b, ci:] = 0.0
                break

            spk[b, pos:raw_end] = train
            bnd[b, ci] = raw_end - 1
            pos = raw_end

    return spk, bnd, valid


def build_spike_batch_from_ids(seq_ids_batch, cache_by_id, max_steps):
    B, S = seq_ids_batch.shape
    spk = np.zeros((B, max_steps, N_INPUT), dtype=np.float32)
    bnd = np.zeros((B, S), dtype=np.int64)
    valid = np.ones((B, S), dtype=np.float32)
    for b in range(B):
        pos = 0
        row = seq_ids_batch[b]
        for ci, cid in enumerate(row):
            train = cache_by_id[int(cid)]
            raw_end = pos + train.shape[0]
            if raw_end > max_steps:
                remain = max_steps - pos
                if remain > 0:
                    spk[b, pos:max_steps] = train[:remain]
                bnd[b, ci:] = max_steps - 1
                valid[b, ci:] = 0.0
                break
            spk[b, pos:raw_end] = train
            bnd[b, ci] = raw_end - 1
            pos = raw_end
    return spk, bnd, valid


def masked_mean(values, mask):
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


# ============================================================
# [SECTION 4] RWKV + SPIKING MODEL + PHASE 3 STRUCTURE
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


class RWKVBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        x = x + self.tm(self.ln1(x))
        x = x + self.cm(self.ln2(x))
        return x


class GLIMSpikingLM(nn.Module):
    def __init__(self, vocab_size, gahwoek_feat=None, gahwoek_plus_feat=None):
        super().__init__()
        self.fc_enc = nn.Linear(N_INPUT, HIDDEN)
        self.lif_enc = snn.Leaky(beta=LIF_BETA)
        self.blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, vocab_size)

        # Phase 2 residual branch stays alive so the v30p2 checkpoint can load.
        if gahwoek_feat is not None:
            self.register_buffer('gahwoek_feat', gahwoek_feat)
            self.gahwoek_proj = nn.Linear(GAHWOEK_DIM, HIDDEN)
            self.gahwoek_res_scale = nn.Parameter(torch.tensor(1.0))

        # Phase 3 branch: FiLM modulation with richer, less ambiguous features.
        if gahwoek_plus_feat is not None:
            self.register_buffer('gahwoek_plus_feat', gahwoek_plus_feat)
            self.gahwoek_film = nn.Linear(GAHWOEK_PLUS_DIM, HIDDEN * 2)
            self.gahwoek_film_scale = nn.Parameter(torch.tensor(0.10))

        # Phase 5: auxiliary reconstruction heads (disabled when AUX_ENABLED=False)
        if AUX_ENABLED:
            self.aux_cho = nn.Linear(HIDDEN, N_CHO_AUX)
            self.aux_jung = nn.Linear(HIDDEN, N_JUNG_AUX)
            self.aux_jong = nn.Linear(HIDDEN, N_JONG_AUX)
            self.aux_dir = nn.Linear(HIDDEN, N_DIR_AUX)
            self.aux_compound = nn.Linear(HIDDEN, 1)

    def forward(self, x, bnd, char_ids=None, return_aux=False):
        B, T, _ = x.shape
        # Important compile fix:
        # `x` enters the model as float32, but inside autocast `fc_enc(x)` becomes bf16.
        # Phase 2/early Phase 3 initialized `mem` from x.dtype, which left `mem=float32`
        # while the actual LIF input was bf16. snnTorch then kept recompiling
        # `mem_reset` due to dtype mismatch ("expected BFloat16, actual Float").
        #
        # Fix: project first, then initialize membrane state from the projected
        # tensor dtype. This keeps LIF input/membrane dtype aligned from step 0.
        x_proj = self.fc_enc(x)
        mem = self.lif_enc.init_leaky().to(device=x_proj.device, dtype=x_proj.dtype)
        mem_rec = torch.zeros(B, T, HIDDEN, device=x_proj.device, dtype=x_proj.dtype)

        for t in range(T):
            _, mem = self.lif_enc(x_proj[:, t, :], mem)
            mem_rec[:, t, :] = mem

        # ── Mean Pooling (cumsum trick) ──
        # 기존: boundary 위치의 마지막 state만 gather → 시간축 정보 손실
        # 개선: 각 글자 구간의 모든 membrane state를 평균 → 시간축 정보 보존
        B_size, S_size = bnd.shape
        char_starts = torch.zeros_like(bnd)
        char_starts[:, 1:] = bnd[:, :-1] + 1

        cum_mem = torch.cumsum(mem_rec, dim=1)
        cum_mem_pad = F.pad(cum_mem, (0, 0, 1, 0))  # (B, T+1, HIDDEN)

        end_vals = torch.gather(cum_mem_pad, 1, (bnd + 1).unsqueeze(-1).expand(-1, -1, HIDDEN))
        start_vals = torch.gather(cum_mem_pad, 1, char_starts.unsqueeze(-1).expand(-1, -1, HIDDEN))
        char_sums = end_vals - start_vals

        char_lens = (bnd - char_starts + 1).float().unsqueeze(-1).clamp(min=1)
        states = char_sums / char_lens

        if char_ids is not None and hasattr(self, 'gahwoek_proj'):
            gf = self.gahwoek_feat[char_ids]
            states = states + self.gahwoek_res_scale * self.gahwoek_proj(gf)

        if char_ids is not None and hasattr(self, 'gahwoek_film'):
            gf_plus = self.gahwoek_plus_feat[char_ids]
            gamma, beta = self.gahwoek_film(gf_plus).chunk(2, dim=-1)
            film_scale = torch.tanh(self.gahwoek_film_scale)
            states = states * (1.0 + film_scale * torch.tanh(gamma)) + film_scale * beta

        for block in self.blocks:
            states = block(states)

        lm_logits = self.head(states)

        if not return_aux or not AUX_ENABLED:
            return lm_logits

        aux = {
            'cho': self.aux_cho(states),
            'jung': self.aux_jung(states),
            'jong': self.aux_jong(states),
            'dir': self.aux_dir(states),
            'compound': self.aux_compound(states).squeeze(-1),
        }
        return lm_logits, aux


def sanitize_state_dict(state):
    return {k.replace('_orig_mod.', ''): v for k, v in state.items()}


def unwrap_model(model):
    return model._orig_mod if hasattr(model, '_orig_mod') else model


def choose_existing_checkpoint(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def load_checkpoint_with_input_expansion(model, checkpoint_path):
    """Load a Phase 2/3 checkpoint into Phase 4.

    The only intentional shape mismatch is fc_enc.weight:
    - old checkpoints: [HIDDEN, 7]
    - Phase 4 input   : [HIDDEN, 11]

    We reuse the old 7 channels exactly, then seed the new direction channels
    from the old X/Y channels:
      UP/DOWN  <- 0.5 * old X column
      LEFT/RIGHT <- 0.5 * old Y column
    """
    core = unwrap_model(model)
    model_state = core.state_dict()
    raw = torch.load(checkpoint_path, map_location=DEVICE)
    incoming = sanitize_state_dict(raw["model_state"] if isinstance(raw, dict) and "model_state" in raw else raw)
    patched = {}
    reused = []
    expanded = []
    skipped = []

    for key, target in model_state.items():
        patched[key] = target.clone()

    for key, value in incoming.items():
        if key not in model_state:
            skipped.append(key)
            continue

        target = model_state[key]

        if target.shape == value.shape:
            patched[key] = value
            reused.append(key)
            continue

        if key == 'fc_enc.weight' and target.shape[0] == value.shape[0] and target.shape[1] == N_INPUT and value.shape[1] == LEGACY_INPUT_DIM:
            expanded_weight = target.clone()
            expanded_weight[:, :LEGACY_INPUT_DIM] = value
            # Direction channels are initialized from old axis channels.
            expanded_weight[:, CH_UP] = 0.5 * value[:, CH_X]
            expanded_weight[:, CH_DOWN] = 0.5 * value[:, CH_X]
            expanded_weight[:, CH_LEFT] = 0.5 * value[:, CH_Y]
            expanded_weight[:, CH_RIGHT] = 0.5 * value[:, CH_Y]
            patched[key] = expanded_weight
            expanded.append(key)
            continue

        skipped.append(key)

    core.load_state_dict(patched, strict=True)
    return reused, expanded, skipped


def compute_masked_ce(logits, targets, valid_mask):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    flat_mask = valid_mask.reshape(-1)
    ce = F.cross_entropy(flat_logits, flat_targets, reduction='none')
    return masked_mean(ce, flat_mask)


def compute_masked_aux_ce(logits, targets, valid_mask):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    flat_mask = valid_mask.reshape(-1)
    ce = F.cross_entropy(flat_logits, flat_targets, reduction='none')
    return masked_mean(ce, flat_mask)


def compute_masked_aux_bce(logits, targets, valid_mask):
    flat_logits = logits.reshape(-1)
    flat_targets = targets.reshape(-1)
    flat_mask = valid_mask.reshape(-1)
    bce = F.binary_cross_entropy_with_logits(flat_logits, flat_targets, reduction='none')
    return masked_mean(bce, flat_mask)


def compute_masked_hamming_penalty(logits, targets, valid_mask, hamming_matrix):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    flat_mask = valid_mask.reshape(-1)
    probs = torch.softmax(flat_logits.float(), dim=-1)
    h_rows = hamming_matrix[flat_targets]
    penalty = (probs * h_rows).sum(-1)
    return masked_mean(penalty, flat_mask)


def compute_masked_aux_dir_bce(logits, targets, valid_mask):
    # multilabel: logits (B,T,4), targets (B,T,4), valid_mask (B,T)
    flat_logits = logits.reshape(-1, N_DIR_AUX)
    flat_targets = targets.reshape(-1, N_DIR_AUX)
    flat_mask = valid_mask.reshape(-1)
    bce = F.binary_cross_entropy_with_logits(flat_logits, flat_targets, reduction='none').mean(-1)
    return masked_mean(bce, flat_mask)


# ============================================================
# [SECTION 5] TRAINING WITH HAMMING + GAHWOEK + AUXILIARY STRUCTURE LOSS
# ============================================================
# 1M 체크포인트에서 이어서 학습 (10M 코퍼스)
_ckpt_path = None
_ckpt_meta = None  # char2idx는 새 코퍼스에서 재구성, 모델 가중치만 로드

assert os.path.exists(CORPUS_PATH), f"❌ '{CORPUS_PATH}' 파일 없음!"

with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text = f.read(CORPUS_CHARS)

if _ckpt_meta:
    char2idx = _ckpt_meta["char2idx"]
else:
    chars = sorted(set(text))
    char2idx = {c: i + 1 for i, c in enumerate(chars)}
    char2idx['<UNK>'] = 0

cache = {c: char_to_spike_train(c) for c in char2idx}

# 인덱스 기반 — train/val 텍스트 영역 분리 (leakage 방지)
split_char = int(len(text) * 0.9)
text_ids_np = np.fromiter(
    (char2idx.get(c, 0) for c in text),
    dtype=np.int64,
    count=len(text)
)
train_ids_np = text_ids_np[:split_char]
val_ids_np = text_ids_np[split_char:]


def build_stream_arrays(id_array, batch_size):
    usable_tokens = (len(id_array) // batch_size) * batch_size
    if usable_tokens <= batch_size:
        raise ValueError("Not enough tokens to build stream arrays.")
    streams = id_array[:usable_tokens].reshape(batch_size, -1)
    return streams[:, :-1].copy(), streams[:, 1:].copy()


def stream_positions(stream_x):
    max_start = stream_x.shape[1] - SEQ_LEN
    if max_start < 0:
        return np.empty(0, dtype=np.int64)
    return np.arange(0, max_start + 1, SEQ_LEN, dtype=np.int64)


train_stream_x, train_stream_y = build_stream_arrays(train_ids_np, BATCH_SIZE)
val_stream_x, val_stream_y = build_stream_arrays(val_ids_np, BATCH_SIZE)
train_positions = stream_positions(train_stream_x)
val_positions = stream_positions(val_stream_x)

# 전체 텍스트를 id 배열로 한 번만 변환
idx2char_global = {v: k for k, v in char2idx.items()}
cache_by_id = [cache[idx2char_global[i]] for i in range(len(char2idx))]

# ── Spike GPU Cache ──
_max_char_spike_len = max(c.shape[0] for c in cache_by_id)
_V = len(cache_by_id)
_spike_pad_np = np.zeros((_V, _max_char_spike_len, N_INPUT), dtype=np.float32)
_spike_len_np = np.zeros(_V, dtype=np.int64)
for _i in range(_V):
    _L = cache_by_id[_i].shape[0]
    _spike_pad_np[_i, :_L] = cache_by_id[_i]
    _spike_len_np[_i] = _L
spike_cache_gpu = torch.tensor(_spike_pad_np, device=DEVICE)
spike_len_gpu = torch.tensor(_spike_len_np, device=DEVICE)
print(f"⚡ Spike GPU cache built! V={_V}, max_char_len={_max_char_spike_len}")
del _spike_pad_np


# ── 시 생성 함수 (매 EP 끝에 호출) ──
@torch.no_grad()
def sample_next_char(context, temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    context = context[-SEQ_LEN:]
    spk, bnd, _ = build_spike_batch([context], cache, MAX_SPIKE)
    spk_t = torch.tensor(spk, device=DEVICE)
    bnd_t = torch.tensor(bnd, device=DEVICE)
    char_ids_t = torch.tensor([[char2idx.get(c, 0) for c in context]], device=DEVICE)
    with autocast_ctx():
        logits = unwrap_model(model)(spk_t, bnd_t, char_ids=char_ids_t)
    next_logits = logits[0, -1].float()
    if temperature <= 0:
        return idx2char_global.get(int(torch.argmax(next_logits).item()), ' ')
    next_logits = next_logits / temperature
    k = min(top_k, next_logits.numel())
    vals, ids = torch.topk(next_logits, k)
    probs = torch.softmax(vals, dim=-1)
    chosen = ids[torch.multinomial(probs, 1)].item()
    return idx2char_global.get(chosen, ' ')


@torch.no_grad()
def generate_text(prompt, max_new=GEN_MAX_NEW_TOKENS, temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    text = prompt
    for _ in range(max_new):
        text += sample_next_char(text, temperature=temperature, top_k=top_k)
    return text


def run_poetry_test(ep_num):
    unwrap_model(model).eval()
    print(f"\n{'='*60}")
    print(f"📝 EP {ep_num} — 시 생성 테스트")
    print(f"{'='*60}")
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] 프롬프트: {prompt}")
        print("-" * 40)
        print(generate_text(prompt))
    print(f"\n✅ EP {ep_num} 시 생성 완료!")


def pack_batch(bi, bt):
    """GPU-accelerated batch assembly — no Python loops."""
    bi = np.asarray(bi, dtype=np.int64)
    bt = np.asarray(bt, dtype=np.int64)

    bi_t = torch.tensor(bi, device=DEVICE, dtype=torch.long)
    bt_t = torch.tensor(bt, device=DEVICE, dtype=torch.long)
    B, S = bi.shape

    # Vectorized length lookup & cumulative positions
    char_lens = spike_len_gpu[bi_t]                # (B, S)
    cum_lens = torch.cumsum(char_lens, dim=1)      # (B, S)
    starts = torch.zeros_like(cum_lens)
    starts[:, 1:] = cum_lens[:, :-1]
    bnd = (cum_lens - 1).clamp(min=0, max=MAX_SPIKE - 1)

    # Valid mask: once overflow starts, all subsequent positions invalid
    overflow = cum_lens > MAX_SPIKE
    valid = (overflow.cumsum(dim=1) == 0).float() if overflow.any() else torch.ones(B, S, device=DEVICE)

    # Gather all spike patterns: (B, S, max_char_len, N_INPUT)
    all_spikes = spike_cache_gpu[bi_t]
    max_clen = spike_cache_gpu.shape[1]
    t_off = torch.arange(max_clen, device=DEVICE)

    # Target positions & validity
    target_pos = starts.unsqueeze(-1) + t_off       # (B, S, max_clen)
    t_valid = t_off < char_lens.unsqueeze(-1)        # within char length
    pos_valid = target_pos < MAX_SPIKE               # within spike buffer
    mask = t_valid & pos_valid                       # (B, S, max_clen)

    # Scatter into spike tensor
    spk = torch.zeros(B, MAX_SPIKE, N_INPUT, device=DEVICE)
    b_idx = torch.arange(B, device=DEVICE)[:, None, None].expand_as(target_pos)
    flat_mask = mask.reshape(-1)
    spk[b_idx.reshape(-1)[flat_mask], target_pos.reshape(-1)[flat_mask].long()] = \
        all_spikes.reshape(-1, N_INPUT)[flat_mask]

    return spk, bnd, valid, bt_t, bi_t

hamming_matrix = build_hamming_matrix(char2idx).to(DEVICE)
gahwoek_feat = build_gahwoek_features_legacy(char2idx)
gahwoek_plus_feat = build_gahwoek_plus_features(char2idx)
cho_table, jung_table, jong_table, dir_table, compound_table = build_structure_label_tables(char2idx)
cho_table = cho_table.to(DEVICE)
jung_table = jung_table.to(DEVICE)
jong_table = jong_table.to(DEVICE)
dir_table = dir_table.to(DEVICE)
compound_table = compound_table.to(DEVICE)

if _ckpt_meta and "config" in _ckpt_meta:
    HIDDEN = _ckpt_meta["config"].get("hidden", HIDDEN)
    N_LAYERS = _ckpt_meta["config"].get("n_layers", N_LAYERS)
    LIF_BETA = _ckpt_meta["config"].get("lif_beta", LIF_BETA)

model = GLIMSpikingLM(
    len(char2idx),
    gahwoek_feat=gahwoek_feat,
    gahwoek_plus_feat=gahwoek_plus_feat,
).to(DEVICE)

if _ckpt_path:
    load_checkpoint_with_input_expansion(model, _ckpt_path)
    print(f"✅ Checkpoint loaded: {_ckpt_path}")
else:
    print("🆕 Fresh start — no checkpoint loaded.")

if USE_COMPILE and hasattr(torch, "compile"):
    model = torch.compile(model)

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = len(train_positions)
mini_val_chunks = max(1, MINI_VAL_SAMPLES // BATCH_SIZE)

print(f"🔥 GLIM Spiking LM v3.0 Phase 5 — Direction + Hamming + Structure Aux Start!")
print(f"   Corpus: {len(text):,} chars ({len(text)/1_000_000:.1f}M) | Vocab: {len(char2idx):,}")
print(f"   Params: {sum(p.numel() for p in unwrap_model(model).parameters()):,}")
print(f"   Train: {train_stream_x.shape[0]:,} x {train_stream_x.shape[1]:,} | Val: {val_stream_x.shape[0]:,} x {val_stream_x.shape[1]:,} | Batches/EP: {n_batches:,}")
print(f"   HAMMING_ALPHA: {HAMMING_ALPHA} | Legacy dim: {GAHWOEK_DIM} | Plus dim: {GAHWOEK_PLUS_DIM}")
print(f"   Aux heads: {'✅' if AUX_ENABLED else '❌ (disabled)'} | Mean Pooling: ✅ | SEQ_LEN: {SEQ_LEN} | MAX_SPIKE: {MAX_SPIKE}")
print(f"   Direction channels: ✅ | Compound jong: ✅ | FiLM: ✅ | Overflow mask: ✅ | Checkpoint: {'✅' if _ckpt_path else '🆕'}\n")

best_val = float('inf')

for ep in range(EPOCHS):

    model.train()
    total_ce = 0.0
    total_ham = 0.0
    total_valid_ratio = 0.0
    count = 0

    for batch_idx, pos in enumerate(train_positions):
        t_pack_start = time.time()
        bi_np = train_stream_x[:, pos:pos + SEQ_LEN]
        bt_np = train_stream_y[:, pos:pos + SEQ_LEN]
        spk_t, bnd_t, valid_t, bt, bi = pack_batch(bi_np, bt_np)
        t_pack = (time.time() - t_pack_start) * 1000

        t_compute_start = time.time()
        with autocast_ctx():
            logits = model(spk_t, bnd_t, char_ids=bi)
            ce_loss = compute_masked_ce(logits, bt, valid_t)
            hamming_penalty = compute_masked_hamming_penalty(logits, bt, valid_t, hamming_matrix)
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
        cur_batch_size = bi_np.shape[0]
        smp_per_sec = int(cur_batch_size / ((t_pack + t_compute) / 1000)) if (t_pack + t_compute) > 0 else 0

        total_ce += ce_loss.item()
        total_ham += hamming_penalty.item()
        total_valid_ratio += valid_t.mean().item()
        count += 1

        if batch_idx % LOG_EVERY == 0:
            print(
                f"EP {ep+1} | Batch {batch_idx}/{n_batches} | "
                f"CE: {ce_loss.item():.4f} | Ham: {hamming_penalty.item():.4f} | "
                f"Valid: {valid_t.mean().item():.4f} | PPL: {math.exp(min(ce_loss.item(), 20)):.2f} | "
                f"pack: {t_pack:.0f}ms | compute: {t_compute:.0f}ms | {smp_per_sec} smp/s"
            )

        if batch_idx > 0 and batch_idx % MINI_VAL_EVERY == 0:
            model.eval()
            mini_loss, mini_count = 0.0, 0
            mini_positions = val_positions[:mini_val_chunks]
            with torch.no_grad():
                for pos2 in mini_positions:
                    bi2_np = val_stream_x[:, pos2:pos2 + SEQ_LEN]
                    bt2_np = val_stream_y[:, pos2:pos2 + SEQ_LEN]
                    spk_t2, bnd_t2, valid_t2, bt2, bi2 = pack_batch(bi2_np, bt2_np)
                    with autocast_ctx():
                        logits2 = model(spk_t2, bnd_t2, char_ids=bi2)
                        loss2 = compute_masked_ce(logits2, bt2, valid_t2)
                    mini_loss += loss2.item(); mini_count += 1
            mini_bpc = (mini_loss / mini_count) / math.log(2)
            print(f"[MiniVal] EP {ep+1} | Batch {batch_idx} | BPC: {mini_bpc:.4f} | PPL: {math.exp(min(mini_loss/mini_count, 20)):.2f}")
            model.train()

    avg_train_ce = total_ce / count
    avg_train_ham = total_ham / count
    avg_valid_ratio = total_valid_ratio / count

    model.eval()
    val_loss = 0.0
    val_count = 0

    with torch.no_grad():
        for pos in val_positions:
            bi_np = val_stream_x[:, pos:pos + SEQ_LEN]
            bt_np = val_stream_y[:, pos:pos + SEQ_LEN]
            spk_t, bnd_t, valid_t, bt, bi = pack_batch(bi_np, bt_np)
            with autocast_ctx():
                logits = model(spk_t, bnd_t, char_ids=bi)
                loss = compute_masked_ce(logits, bt, valid_t)

            val_loss += loss.item()
            val_count += 1

    avg_val_ce = val_loss / val_count
    val_bpc = avg_val_ce / math.log(2)

    core = unwrap_model(model)
    res_scale = core.gahwoek_res_scale.item() if hasattr(core, 'gahwoek_res_scale') else 0.0
    film_scale = math.tanh(core.gahwoek_film_scale.item()) if hasattr(core, 'gahwoek_film_scale') else 0.0

    print(
        f"✅ EP {ep+1} | Train CE: {avg_train_ce:.4f} | Ham: {avg_train_ham:.4f} | "
        f"Val CE: {avg_val_ce:.4f} | Val PPL: {math.exp(min(avg_val_ce, 20)):.2f} | Val BPC: {val_bpc:.4f} | "
        f"ResScale: {res_scale:.4f} | FiLMScale: {film_scale:.4f}"
    )

    ckpt_data = {
        "model_state": unwrap_model(model).state_dict(),
        "char2idx": char2idx,
        "config": {
            "seq_len": SEQ_LEN,
            "hidden": HIDDEN,
            "n_layers": N_LAYERS,
            "lif_beta": LIF_BETA,
            "n_input": N_INPUT,
            "gahwoek_dim": GAHWOEK_DIM,
            "gahwoek_plus_dim": GAHWOEK_PLUS_DIM,
        }
    }
    torch.save(ckpt_data, LATEST_SAVE_PATH)
    print(f"💾 EP {ep+1} checkpoint saved! ({LATEST_SAVE_PATH})")

    if avg_val_ce < best_val:
        best_val = avg_val_ce
        torch.save(ckpt_data, SAVE_PATH)
        print(f"💾 Best model saved! (Val CE: {best_val:.4f})")

    # 매 EP 끝에 시 생성 테스트
    run_poetry_test(ep + 1)
    model.train()

print(f"\n🏆 Done! Best Val CE: {best_val:.4f} | BPC: {best_val / math.log(2):.4f}")
