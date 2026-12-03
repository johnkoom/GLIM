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
    print("⚠️ google.colab unavailable; skipping Drive mount.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ── 설정 ──
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
LOAD_PATHS = [
    '/content/drive/MyDrive/glim_spiking_lm_v30p4.pt',
    '/content/drive/MyDrive/glim_spiking_lm_v30p3.pt',
    '/content/drive/MyDrive/glim_spiking_lm_v30p2.pt',
]
SAVE_PATH = '/content/drive/MyDrive/glim_spiking_lm_v30p5.pt'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEQ_LEN = 32
BATCH_SIZE = 1024
EPOCHS = 1
LR = 8e-4
HIDDEN = 512
N_LAYERS = 6
LIF_BETA = 0.85
CORPUS_CHARS = 10_000_000
MAX_SPIKE = 256
HAMMING_ALPHA = 0.1
LEGACY_INPUT_DIM = 7

# Legacy 4D feature is kept so Phase 2 checkpoint can load as-is.
GAHWOEK_DIM = 4

# New Phase 3 richer feature bank.
# [cho_group, cho_level, cho_double, jong_present,
#  jong_group, jong_level, jong_is_compound, jong_parts]
GAHWOEK_PLUS_DIM = 8

LOG_EVERY = 100
MAX_GRAD_NORM = 1.0

# Auxiliary structure-loss weights.
# Start small: the goal is to preserve structure, not overpower the LM loss.
AUX_CHO_ALPHA = 0.02
AUX_JUNG_ALPHA = 0.02
AUX_JONG_ALPHA = 0.02
AUX_DIR_ALPHA = 0.015
AUX_COMPOUND_ALPHA = 0.01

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
    if '\uAC00' <= char <= '\uD7A3':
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
        if char and '\uAC00' <= char <= '\uD7A3':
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
        if not (char and '\uAC00' <= char <= '\uD7A3'):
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

# Direction classes:
# 0=NONE/OTHER, 1=UP, 2=DOWN, 3=LEFT, 4=RIGHT
N_DIR_AUX = 5
DIR_NONE, DIR_UP_ID, DIR_DOWN_ID, DIR_LEFT_ID, DIR_RIGHT_ID = 0, 1, 2, 3, 4


def dominant_direction_id(jung):
    if jung in {'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ'}:
        return DIR_UP_ID
    if jung in {'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ'}:
        return DIR_DOWN_ID
    if jung in {'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ'}:
        return DIR_LEFT_ID
    if jung in {'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ'}:
        return DIR_RIGHT_ID
    return DIR_NONE


def build_structure_label_tables(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}

    cho_table = torch.zeros(V, dtype=torch.long)
    jung_table = torch.zeros(V, dtype=torch.long)
    jong_table = torch.zeros(V, dtype=torch.long)
    dir_table = torch.zeros(V, dtype=torch.long)
    compound_table = torch.zeros(V, dtype=torch.float32)

    for idx in range(V):
        char = idx2char.get(idx, '')
        if not (char and '\uAC00' <= char <= '\uD7A3'):
            continue

        result = decompose_syllable(char)
        if not result:
            continue

        cho, jung, jong = result

        cho_table[idx] = CHO_TO_INDEX[cho] + 1
        jung_table[idx] = JUNG_TO_INDEX[jung] + 1
        dir_table[idx] = dominant_direction_id(jung)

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
    if '\uAC00' <= char <= '\uD7A3':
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

        # Phase 5: auxiliary reconstruction heads.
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

        states = torch.gather(mem_rec, 1, bnd.unsqueeze(-1).expand(-1, -1, HIDDEN))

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

        if not return_aux:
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
    incoming = sanitize_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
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
    flat_logits = logits.view(-1, logits.size(-1))
    flat_targets = targets.view(-1)
    flat_mask = valid_mask.view(-1)
    ce = F.cross_entropy(flat_logits, flat_targets, reduction='none')
    return masked_mean(ce, flat_mask)


def compute_masked_aux_ce(logits, targets, valid_mask):
    flat_logits = logits.view(-1, logits.size(-1))
    flat_targets = targets.view(-1)
    flat_mask = valid_mask.view(-1)
    ce = F.cross_entropy(flat_logits, flat_targets, reduction='none')
    return masked_mean(ce, flat_mask)


def compute_masked_aux_bce(logits, targets, valid_mask):
    flat_logits = logits.view(-1)
    flat_targets = targets.view(-1)
    flat_mask = valid_mask.view(-1)
    bce = F.binary_cross_entropy_with_logits(flat_logits, flat_targets, reduction='none')
    return masked_mean(bce, flat_mask)


def compute_masked_hamming_penalty(logits, targets, valid_mask, hamming_matrix):
    flat_logits = logits.view(-1, logits.size(-1))
    flat_targets = targets.view(-1)
    flat_mask = valid_mask.view(-1)
    probs = torch.softmax(flat_logits.float(), dim=-1)
    h_rows = hamming_matrix[flat_targets]
    penalty = (probs * h_rows).sum(-1)
    return masked_mean(penalty, flat_mask)


# ============================================================
# [SECTION 5] TRAINING WITH HAMMING + GAHWOEK + AUXILIARY STRUCTURE LOSS
# ============================================================
assert os.path.exists(CORPUS_PATH), f"❌ '{CORPUS_PATH}' 파일 없음!"

with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text = f.read(CORPUS_CHARS)

chars = sorted(set(text))
char2idx = {c: i + 1 for i, c in enumerate(chars)}
char2idx['<UNK>'] = 0

cache = {c: char_to_spike_train(c) for c in char2idx}

seqs = [text[i:i + SEQ_LEN] for i in range(len(text) - SEQ_LEN)]
tgts = [[char2idx.get(text[i + j + 1], 0) for j in range(SEQ_LEN)] for i in range(len(text) - SEQ_LEN)]
seq_ids = [[char2idx.get(c, 0) for c in seq] for seq in seqs]

split = int(len(seqs) * 0.9)
train_seqs, val_seqs = seqs[:split], seqs[split:]
train_tgts, val_tgts = tgts[:split], tgts[split:]
train_ids, val_ids = seq_ids[:split], seq_ids[split:]

hamming_matrix = build_hamming_matrix(char2idx).to(DEVICE)
gahwoek_feat = build_gahwoek_features_legacy(char2idx)
gahwoek_plus_feat = build_gahwoek_plus_features(char2idx)
cho_table, jung_table, jong_table, dir_table, compound_table = build_structure_label_tables(char2idx)
cho_table = cho_table.to(DEVICE)
jung_table = jung_table.to(DEVICE)
jong_table = jong_table.to(DEVICE)
dir_table = dir_table.to(DEVICE)
compound_table = compound_table.to(DEVICE)

model = GLIMSpikingLM(
    len(char2idx),
    gahwoek_feat=gahwoek_feat,
    gahwoek_plus_feat=gahwoek_plus_feat,
).to(DEVICE)

checkpoint_path = choose_existing_checkpoint(LOAD_PATHS)
if checkpoint_path is not None:
    reused, expanded, skipped = load_checkpoint_with_input_expansion(model, checkpoint_path)
    print(f"📦 Checkpoint loaded for Phase 5: {checkpoint_path}")
    print(f"   Reused keys: {len(reused)}")
    print(f"   Expanded keys: {expanded if expanded else 'none'}")
    print(f"   Skipped keys: {len(skipped)}")
else:
    print("⚠️ No prior checkpoint found; Phase 5 starts from scratch.")

if hasattr(torch, "compile"):
    model = torch.compile(model)

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = math.ceil(len(train_seqs) / BATCH_SIZE)

print(f"🔥 GLIM Spiking LM v3.0 Phase 5 — Direction + Hamming + Structure Aux Start!")
print(f"   Params: {sum(p.numel() for p in unwrap_model(model).parameters()):,}")
print(f"   Train: {len(train_seqs):,} | Val: {len(val_seqs):,} | Batches/EP: {n_batches:,}")
print(f"   HAMMING_ALPHA: {HAMMING_ALPHA} | Legacy dim: {GAHWOEK_DIM} | Plus dim: {GAHWOEK_PLUS_DIM}")
print(
    f"   Aux weights: cho={AUX_CHO_ALPHA} jung={AUX_JUNG_ALPHA} "
    f"jong={AUX_JONG_ALPHA} dir={AUX_DIR_ALPHA} compound={AUX_COMPOUND_ALPHA}"
)
print(f"   Direction channels: ✅ | Compound jong: ✅ | FiLM: ✅ | Aux heads: ✅ | Overflow mask: ✅ | Checkpoint: ✅\n")

best_val = float('inf')

for ep in range(EPOCHS):
    model.train()
    total_ce = 0.0
    total_ham = 0.0
    total_aux = 0.0
    total_valid_ratio = 0.0
    count = 0

    for i in range(0, len(train_seqs), BATCH_SIZE):
        bs = train_seqs[i:i + BATCH_SIZE]
        bt = torch.tensor(train_tgts[i:i + BATCH_SIZE], device=DEVICE)
        bi = torch.tensor(train_ids[i:i + BATCH_SIZE], device=DEVICE)
        spk, bnd, valid = build_spike_batch(bs, cache, MAX_SPIKE)
        spk_t = torch.tensor(spk, device=DEVICE)
        bnd_t = torch.tensor(bnd, device=DEVICE)
        valid_t = torch.tensor(valid, device=DEVICE)

        aux_cho_t = cho_table[bi]
        aux_jung_t = jung_table[bi]
        aux_jong_t = jong_table[bi]
        aux_dir_t = dir_table[bi]
        aux_compound_t = compound_table[bi]

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, aux_logits = model(spk_t, bnd_t, char_ids=bi, return_aux=True)
            ce_loss = compute_masked_ce(logits, bt, valid_t)
            hamming_penalty = compute_masked_hamming_penalty(logits, bt, valid_t, hamming_matrix)
            aux_cho_loss = compute_masked_aux_ce(aux_logits['cho'], aux_cho_t, valid_t)
            aux_jung_loss = compute_masked_aux_ce(aux_logits['jung'], aux_jung_t, valid_t)
            aux_jong_loss = compute_masked_aux_ce(aux_logits['jong'], aux_jong_t, valid_t)
            aux_dir_loss = compute_masked_aux_ce(aux_logits['dir'], aux_dir_t, valid_t)
            aux_compound_loss = compute_masked_aux_bce(aux_logits['compound'], aux_compound_t, valid_t)
            aux_loss = (
                AUX_CHO_ALPHA * aux_cho_loss
                + AUX_JUNG_ALPHA * aux_jung_loss
                + AUX_JONG_ALPHA * aux_jong_loss
                + AUX_DIR_ALPHA * aux_dir_loss
                + AUX_COMPOUND_ALPHA * aux_compound_loss
            )
            loss = ce_loss + HAMMING_ALPHA * hamming_penalty + aux_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        opt.step()

        total_ce += ce_loss.item()
        total_ham += hamming_penalty.item()
        total_aux += aux_loss.item()
        total_valid_ratio += valid_t.mean().item()
        count += 1

        batch_idx = i // BATCH_SIZE
        if batch_idx % LOG_EVERY == 0:
            print(
                f"EP {ep+1} | Batch {batch_idx}/{n_batches} | "
                f"CE: {ce_loss.item():.4f} | Ham: {hamming_penalty.item():.4f} | Aux: {aux_loss.item():.4f} | "
                f"Valid: {valid_t.mean().item():.4f} | PPL: {math.exp(min(ce_loss.item(), 20)):.2f}"
            )

    avg_train_ce = total_ce / count
    avg_train_ham = total_ham / count
    avg_train_aux = total_aux / count
    avg_valid_ratio = total_valid_ratio / count

    model.eval()
    val_loss = 0.0
    val_valid_ratio = 0.0
    val_count = 0

    with torch.no_grad():
        for i in range(0, len(val_seqs), BATCH_SIZE):
            bs = val_seqs[i:i + BATCH_SIZE]
            bt = torch.tensor(val_tgts[i:i + BATCH_SIZE], device=DEVICE)
            bi = torch.tensor(val_ids[i:i + BATCH_SIZE], device=DEVICE)
            spk, bnd, valid = build_spike_batch(bs, cache, MAX_SPIKE)
            spk_t = torch.tensor(spk, device=DEVICE)
            bnd_t = torch.tensor(bnd, device=DEVICE)
            valid_t = torch.tensor(valid, device=DEVICE)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(spk_t, bnd_t, char_ids=bi)
                loss = compute_masked_ce(logits, bt, valid_t)

            val_loss += loss.item()
            val_valid_ratio += valid_t.mean().item()
            val_count += 1

    avg_val = val_loss / val_count
    val_bpc = avg_val / math.log(2)
    avg_val_valid_ratio = val_valid_ratio / val_count

    core = unwrap_model(model)
    res_scale = core.gahwoek_res_scale.item() if hasattr(core, 'gahwoek_res_scale') else 0.0
    film_scale = math.tanh(core.gahwoek_film_scale.item()) if hasattr(core, 'gahwoek_film_scale') else 0.0

    print(
        f"✅ EP {ep+1} | Train CE: {avg_train_ce:.4f} | Ham: {avg_train_ham:.4f} | Aux: {avg_train_aux:.4f} | "
        f"Train Valid: {avg_valid_ratio:.4f} | Val Loss: {avg_val:.4f} | "
        f"Val PPL: {math.exp(min(avg_val, 20)):.2f} | Val BPC: {val_bpc:.4f} | "
        f"Val Valid: {avg_val_valid_ratio:.4f} | ResScale: {res_scale:.4f} | FiLMScale: {film_scale:.4f}"
    )

    if avg_val < best_val:
        best_val = avg_val
        torch.save(unwrap_model(model).state_dict(), SAVE_PATH)
        print(f"💾 Best model saved! (Val Loss: {best_val:.4f})")

print(f"\n🏆 Done! Best Val Loss: {best_val:.4f} | BPC: {best_val / math.log(2):.4f}")
