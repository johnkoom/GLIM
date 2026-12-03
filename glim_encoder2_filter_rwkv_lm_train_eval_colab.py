# ============================================================
# GLIM Encoder2 Filter -> RWKV LM (Colab)
# ============================================================
#
# Purpose:
# - Standalone Colab training file.
# - Copy/paste or upload to A100/H100 Colab and just run.
# - Logs batch progress like the earlier v30 scripts.
#
# Core idea:
# 1. Encode Hangul with GLIM Encoder2 (reversible 58-bit format)
# 2. Parse into structured planes
# 3. Pass through filter-only structural front-end
# 4. Feed filtered states into RWKV-like context mixer
# 5. Train next-character LM with sequence-level CE
#
# This file is intentionally standalone so later Claude/Codex can read it
# without needing local imports from other files.

import csv
import math
import os
import random
import sys
import time
import unicodedata
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    print("[WARN] google.colab unavailable; skipping Drive mount.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ============================================================
# [SECTION 0] CONFIG
# ============================================================
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
SAVE_PATH = '/content/drive/MyDrive/glim_encoder2_filter_rwkv_lm_train_eval_diag.pt'
LATEST_SAVE_PATH = '/content/drive/MyDrive/glim_encoder2_filter_rwkv_lm_train_eval_latest.pt'
BEST_MINI_SAVE_PATH = '/content/drive/MyDrive/glim_encoder2_filter_rwkv_lm_train_eval_bestmini.pt'
OUTPUT_DIR = '/content/drive/MyDrive/glim_encoder2_filter_rwkv_lm_train_eval_reports'
PUBLIC_EVAL_MD_PATH = os.path.join(OUTPUT_DIR, 'public_eval_latest.md')
PUBLIC_EVAL_CSV_PATH = os.path.join(OUTPUT_DIR, 'public_eval_history.csv')
LOAD_PATHS = [
    LATEST_SAVE_PATH,
    '/content/drive/MyDrive/glim_encoder2_filter_rwkv_lm_diag.pt',
]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEQ_LEN = 32
BATCH_SIZE = 1024
EPOCHS = 10
LR = 5e-5
HIDDEN = 512
N_LAYERS = 6
CORPUS_CHARS = 10_000_000
LOG_EVERY = 100
MINI_VAL_EVERY = 1000
SAVE_EVERY = 1000
MINI_VAL_SAMPLES = 8192
PUBLIC_EVAL_EVERY = 2000
PUBLIC_EVAL_VAL_SAMPLES = 4096
EARLY_STOP_MINI_PATIENCE = 6
MAX_GRAD_NORM = 1.0
PROBE_ALPHA = 0.03
USE_COMPILE = False
AUTO_DISCONNECT = True
GEN_MAX_NEW_TOKENS = 160
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40
PUBLIC_EVAL_SEEDS = [11]
REFERENCE_BASELINE_BPC = 3.3925

PROMPTS = [
    "봄비가 내리는 저녁,",
    "창문에 맺힌 물방울이",
    "서울의 새벽 지하철은",
    "너 없는 방 안에서",
]

print(f"[Device] {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# ============================================================
# [SECTION 1] GLIM ENCODER2
# ============================================================
X = "10"
Y = "11"
O = "0"

DIR_UP = "00"
DIR_DOWN = "01"
DIR_LEFT = "10"
DIR_RIGHT = "11"

CONSONANT_BITS = {
    'ㄱ': X + Y,
    'ㄲ': X + Y + X + Y,
    'ㄴ': Y + X,
    'ㄷ': X + Y + X,
    'ㄸ': X + Y + X + X + Y + X,
    'ㄹ': X + Y + X + Y + X,
    'ㅁ': Y + X + Y + X,
    'ㅂ': Y + Y + X + X,
    'ㅃ': Y + Y + X + X + Y + Y + X + X,
    'ㅅ': Y + Y,
    'ㅆ': Y + Y + Y + Y,
    'ㅇ': O,
    'ㅈ': X + Y + Y,
    'ㅉ': X + Y + Y + X + Y + Y,
    'ㅊ': Y + X + Y + Y,
    'ㅋ': X + X + Y,
    'ㅌ': X + Y + X + X,
    'ㅍ': X + Y + Y + X,
    'ㅎ': Y + X + O,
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

VOWEL_BITS = {
    'ㅏ': Y + DIR_RIGHT,
    'ㅐ': Y + DIR_RIGHT + Y,
    'ㅑ': Y + DIR_RIGHT + Y + DIR_RIGHT,
    'ㅒ': Y + DIR_RIGHT + Y + DIR_RIGHT + Y,
    'ㅓ': Y + DIR_LEFT,
    'ㅔ': Y + DIR_LEFT + Y,
    'ㅕ': Y + DIR_LEFT + Y + DIR_LEFT,
    'ㅖ': Y + DIR_LEFT + Y + DIR_LEFT + Y,
    'ㅗ': X + DIR_UP,
    'ㅘ': X + DIR_UP + Y + DIR_RIGHT,
    'ㅙ': X + DIR_UP + Y + DIR_RIGHT + Y,
    'ㅚ': X + DIR_UP + Y,
    'ㅛ': X + DIR_UP + X + DIR_UP,
    'ㅜ': X + DIR_DOWN,
    'ㅝ': X + DIR_DOWN + Y + DIR_LEFT,
    'ㅞ': X + DIR_DOWN + Y + DIR_LEFT + Y,
    'ㅟ': X + DIR_DOWN + Y,
    'ㅠ': X + DIR_DOWN + X + DIR_DOWN,
    'ㅡ': X,
    'ㅢ': X + Y,
    'ㅣ': Y,
}

CHOSUNG_LIST = [
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ',
    'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ'
]
JUNGSUNG_LIST = [
    'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ',
    'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ'
]
JONGSUNG_LIST = [
    '', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ',
    'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ',
    'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ'
]

CHO_SLOT_BITS = 16
JUNG_SLOT_BITS = 10
JONG_SLOT_BITS = 18
CHO_LEN_BITS = 5
JUNG_LEN_BITS = 4
JONG_LEN_BITS = 5
TOTAL_BITS = CHO_LEN_BITS + CHO_SLOT_BITS + JUNG_LEN_BITS + JUNG_SLOT_BITS + JONG_LEN_BITS + JONG_SLOT_BITS


def decompose_syllable(char):
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho = code // (21 * 28)
    jung = (code % (21 * 28)) // 28
    jong = code % 28
    return CHOSUNG_LIST[cho], JUNGSUNG_LIST[jung], JONGSUNG_LIST[jong]


def get_consonant_bits(jamo):
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return None


def get_vowel_bits(jamo):
    return VOWEL_BITS.get(jamo)


def int_to_bits(value, width):
    return format(value, f"0{width}b")


def bits_to_int(bits):
    return int(bits, 2) if bits else 0


def pad_slot(bits, slot_size):
    if len(bits) > slot_size:
        raise ValueError(f"slot overflow: len={len(bits)} > slot={slot_size}")
    return bits.ljust(slot_size, '0')


def encode_syllable_glim2(char):
    result = decompose_syllable(char)
    if result is None:
        return None
    cho, jung, jong = result
    cho_bits = get_consonant_bits(cho)
    jung_bits = get_vowel_bits(jung)
    jong_bits = get_consonant_bits(jong) if jong else ""
    return (
        int_to_bits(len(cho_bits), CHO_LEN_BITS) +
        pad_slot(cho_bits, CHO_SLOT_BITS) +
        int_to_bits(len(jung_bits), JUNG_LEN_BITS) +
        pad_slot(jung_bits, JUNG_SLOT_BITS) +
        int_to_bits(len(jong_bits), JONG_LEN_BITS) +
        pad_slot(jong_bits, JONG_SLOT_BITS)
    )


# ============================================================
# [SECTION 2] FILTER FRONT-END
# ============================================================
DIR_NONE_ID = 0
DIR_UP_ID = 1
DIR_DOWN_ID = 2
DIR_LEFT_ID = 3
DIR_RIGHT_ID = 4
NUM_DIR_CLASSES = 5

PAD_CHAR = "\0"
OTHER_FALLBACK_CHAR = "A"

CHAR_TYPE_PAD = 0
CHAR_TYPE_HANGUL = 1
CHAR_TYPE_SPACE = 2
CHAR_TYPE_PUNCT = 3
CHAR_TYPE_OTHER = 4
NUM_CHAR_TYPES = 5

# [0] cho_len_norm
# [1] jung_len_norm
# [2] jong_len_norm
# [3] has_jong
# [4] is_compound_jong
# [5] is_hangul
# [6:11] direction one-hot
# [11:16] char type one-hot
CONTROL_DIM = 16


def dominant_direction_id(jung):
    if jung in {'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ'}:
        return DIR_UP_ID
    if jung in {'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ'}:
        return DIR_DOWN_ID
    if jung in {'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ'}:
        return DIR_LEFT_ID
    if jung in {'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ'}:
        return DIR_RIGHT_ID
    return DIR_NONE_ID


def is_hangul_syllable(char):
    return len(char) == 1 and 0xAC00 <= ord(char) <= 0xD7A3


def char_type_id(char):
    if char == PAD_CHAR:
        return CHAR_TYPE_PAD
    if is_hangul_syllable(char):
        return CHAR_TYPE_HANGUL
    if char.isspace():
        return CHAR_TYPE_SPACE
    if unicodedata.category(char).startswith("P"):
        return CHAR_TYPE_PUNCT
    return CHAR_TYPE_OTHER


def build_control_vector(cho_len, jung_len, jong_len, has_jong, is_compound_jong, is_hangul, dir_id, ctype_id):
    dir_onehot = torch.zeros(NUM_DIR_CLASSES, dtype=torch.float32)
    dir_onehot[dir_id] = 1.0
    char_type = torch.zeros(NUM_CHAR_TYPES, dtype=torch.float32)
    char_type[ctype_id] = 1.0
    base = torch.tensor(
        [cho_len, jung_len, jong_len, has_jong, is_compound_jong, is_hangul],
        dtype=torch.float32,
    )
    return torch.cat([base, dir_onehot, char_type], dim=0)


def bit_string_to_tensor(bit_string, slot_size):
    values = [1.0 if ch == '1' else 0.0 for ch in bit_string[:slot_size]]
    if len(values) < slot_size:
        values.extend([0.0] * (slot_size - len(values)))
    return torch.tensor(values, dtype=torch.float32)


def mask_from_length(length, slot_size):
    mask = torch.zeros(slot_size, dtype=torch.float32)
    if length > 0:
        mask[:length] = 1.0
    return mask


def parse_glim2_bits(bits):
    if len(bits) != TOTAL_BITS:
        raise ValueError(f"expected {TOTAL_BITS} bits, got {len(bits)}")

    offset = 0
    cho_len = bits_to_int(bits[offset:offset + CHO_LEN_BITS]); offset += CHO_LEN_BITS
    cho_slot = bits[offset:offset + CHO_SLOT_BITS]; offset += CHO_SLOT_BITS
    jung_len = bits_to_int(bits[offset:offset + JUNG_LEN_BITS]); offset += JUNG_LEN_BITS
    jung_slot = bits[offset:offset + JUNG_SLOT_BITS]; offset += JUNG_SLOT_BITS
    jong_len = bits_to_int(bits[offset:offset + JONG_LEN_BITS]); offset += JONG_LEN_BITS
    jong_slot = bits[offset:offset + JONG_SLOT_BITS]

    return {
        "cho_len": torch.tensor(float(cho_len), dtype=torch.float32),
        "jung_len": torch.tensor(float(jung_len), dtype=torch.float32),
        "jong_len": torch.tensor(float(jong_len), dtype=torch.float32),
        "cho_bits": bit_string_to_tensor(cho_slot, CHO_SLOT_BITS),
        "jung_bits": bit_string_to_tensor(jung_slot, JUNG_SLOT_BITS),
        "jong_bits": bit_string_to_tensor(jong_slot, JONG_SLOT_BITS),
        "cho_mask": mask_from_length(cho_len, CHO_SLOT_BITS),
        "jung_mask": mask_from_length(jung_len, JUNG_SLOT_BITS),
        "jong_mask": mask_from_length(jong_len, JONG_SLOT_BITS),
    }


def encode_char_to_planes(char):
    if not is_hangul_syllable(char):
        return {
            "cho_bits": torch.zeros(CHO_SLOT_BITS, dtype=torch.float32),
            "jung_bits": torch.zeros(JUNG_SLOT_BITS, dtype=torch.float32),
            "jong_bits": torch.zeros(JONG_SLOT_BITS, dtype=torch.float32),
            "cho_mask": torch.zeros(CHO_SLOT_BITS, dtype=torch.float32),
            "jung_mask": torch.zeros(JUNG_SLOT_BITS, dtype=torch.float32),
            "jong_mask": torch.zeros(JONG_SLOT_BITS, dtype=torch.float32),
            "slot_valid": torch.zeros(3, dtype=torch.float32),
            "control": build_control_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, DIR_NONE_ID, char_type_id(char)),
            "hangul_mask": torch.tensor(0.0, dtype=torch.float32),
            "cho_label": torch.tensor(0, dtype=torch.long),
            "jung_label": torch.tensor(0, dtype=torch.long),
            "jong_label": torch.tensor(0, dtype=torch.long),
            "dir_label": torch.tensor(DIR_NONE_ID, dtype=torch.long),
            "has_jong_label": torch.tensor(0.0, dtype=torch.float32),
            "compound_label": torch.tensor(0.0, dtype=torch.float32),
        }

    bits = encode_syllable_glim2(char)
    parsed = parse_glim2_bits(bits)
    cho, jung, jong = decompose_syllable(char)

    has_jong = 1.0 if jong else 0.0
    is_compound_jong = 1.0 if jong in COMPOUND_JONG_BITS else 0.0
    dir_id = dominant_direction_id(jung)
    slot_valid = torch.tensor([1.0, 1.0, has_jong], dtype=torch.float32)

    return {
        "cho_bits": parsed["cho_bits"],
        "jung_bits": parsed["jung_bits"],
        "jong_bits": parsed["jong_bits"],
        "cho_mask": parsed["cho_mask"],
        "jung_mask": parsed["jung_mask"],
        "jong_mask": parsed["jong_mask"],
        "slot_valid": slot_valid,
        "control": build_control_vector(
            parsed["cho_len"].item() / CHO_SLOT_BITS,
            parsed["jung_len"].item() / JUNG_SLOT_BITS,
            parsed["jong_len"].item() / JONG_SLOT_BITS,
            has_jong,
            is_compound_jong,
            1.0,
            dir_id,
            CHAR_TYPE_HANGUL,
        ),
        "hangul_mask": torch.tensor(1.0, dtype=torch.float32),
        "cho_label": torch.tensor(CHOSUNG_LIST.index(cho), dtype=torch.long),
        "jung_label": torch.tensor(JUNGSUNG_LIST.index(jung), dtype=torch.long),
        "jong_label": torch.tensor(JONGSUNG_LIST.index(jong), dtype=torch.long),
        "dir_label": torch.tensor(dir_id, dtype=torch.long),
        "has_jong_label": torch.tensor(has_jong, dtype=torch.float32),
        "compound_label": torch.tensor(is_compound_jong, dtype=torch.float32),
    }


def build_char_cache(chars):
    cache = {}
    for ch in chars:
        cache[ch] = encode_char_to_planes(ch)
    cache[PAD_CHAR] = encode_char_to_planes(PAD_CHAR)
    cache[' '] = encode_char_to_planes(' ')
    cache[OTHER_FALLBACK_CHAR] = encode_char_to_planes(OTHER_FALLBACK_CHAR)
    return cache


def build_char_tables(chars):
    fallback = encode_char_to_planes(OTHER_FALLBACK_CHAR)
    size = len(chars) + 1

    tables = {
        "cho_bits": torch.zeros(size, CHO_SLOT_BITS, dtype=torch.float32),
        "jung_bits": torch.zeros(size, JUNG_SLOT_BITS, dtype=torch.float32),
        "jong_bits": torch.zeros(size, JONG_SLOT_BITS, dtype=torch.float32),
        "cho_mask": torch.zeros(size, CHO_SLOT_BITS, dtype=torch.float32),
        "jung_mask": torch.zeros(size, JUNG_SLOT_BITS, dtype=torch.float32),
        "jong_mask": torch.zeros(size, JONG_SLOT_BITS, dtype=torch.float32),
        "slot_valid": torch.zeros(size, 3, dtype=torch.float32),
        "control": torch.zeros(size, CONTROL_DIM, dtype=torch.float32),
        "hangul_mask": torch.zeros(size, dtype=torch.float32),
        "cho_label": torch.zeros(size, dtype=torch.long),
        "jung_label": torch.zeros(size, dtype=torch.long),
        "jong_label": torch.zeros(size, dtype=torch.long),
        "dir_label": torch.zeros(size, dtype=torch.long),
        "has_jong_label": torch.zeros(size, dtype=torch.float32),
        "compound_label": torch.zeros(size, dtype=torch.float32),
    }

    for key, value in fallback.items():
        tables[key][0] = value

    for idx, ch in enumerate(chars, start=1):
        item = encode_char_to_planes(ch)
        for key, value in item.items():
            tables[key][idx] = value

    return tables


def build_glim2_batch_from_cache(seq_list, cache, seq_len, device=None):
    B, T = len(seq_list), seq_len
    pad_item = cache[PAD_CHAR]

    cho_bits = torch.zeros(B, T, CHO_SLOT_BITS, dtype=torch.float32)
    jung_bits = torch.zeros(B, T, JUNG_SLOT_BITS, dtype=torch.float32)
    jong_bits = torch.zeros(B, T, JONG_SLOT_BITS, dtype=torch.float32)
    cho_mask = torch.zeros(B, T, CHO_SLOT_BITS, dtype=torch.float32)
    jung_mask = torch.zeros(B, T, JUNG_SLOT_BITS, dtype=torch.float32)
    jong_mask = torch.zeros(B, T, JONG_SLOT_BITS, dtype=torch.float32)
    slot_valid = torch.zeros(B, T, 3, dtype=torch.float32)
    control = torch.zeros(B, T, CONTROL_DIM, dtype=torch.float32)
    token_mask = torch.zeros(B, T, dtype=torch.float32)
    hangul_mask = torch.zeros(B, T, dtype=torch.float32)
    cho_label = torch.zeros(B, T, dtype=torch.long)
    jung_label = torch.zeros(B, T, dtype=torch.long)
    jong_label = torch.zeros(B, T, dtype=torch.long)
    dir_label = torch.zeros(B, T, dtype=torch.long)
    has_jong_label = torch.zeros(B, T, dtype=torch.float32)
    compound_label = torch.zeros(B, T, dtype=torch.float32)

    for b in range(B):
        for t in range(T):
            cho_bits[b, t] = pad_item["cho_bits"]
            jung_bits[b, t] = pad_item["jung_bits"]
            jong_bits[b, t] = pad_item["jong_bits"]
            cho_mask[b, t] = pad_item["cho_mask"]
            jung_mask[b, t] = pad_item["jung_mask"]
            jong_mask[b, t] = pad_item["jong_mask"]
            slot_valid[b, t] = pad_item["slot_valid"]
            control[b, t] = pad_item["control"]
            hangul_mask[b, t] = pad_item["hangul_mask"]
            cho_label[b, t] = pad_item["cho_label"]
            jung_label[b, t] = pad_item["jung_label"]
            jong_label[b, t] = pad_item["jong_label"]
            dir_label[b, t] = pad_item["dir_label"]
            has_jong_label[b, t] = pad_item["has_jong_label"]
            compound_label[b, t] = pad_item["compound_label"]

    for b, text in enumerate(seq_list):
        limit = min(len(text), seq_len)
        token_mask[b, :limit] = 1.0
        for t, ch in enumerate(text[:seq_len]):
            item = cache.get(ch, cache[OTHER_FALLBACK_CHAR])
            cho_bits[b, t] = item["cho_bits"]
            jung_bits[b, t] = item["jung_bits"]
            jong_bits[b, t] = item["jong_bits"]
            cho_mask[b, t] = item["cho_mask"]
            jung_mask[b, t] = item["jung_mask"]
            jong_mask[b, t] = item["jong_mask"]
            slot_valid[b, t] = item["slot_valid"]
            control[b, t] = item["control"]
            hangul_mask[b, t] = item["hangul_mask"]
            cho_label[b, t] = item["cho_label"]
            jung_label[b, t] = item["jung_label"]
            jong_label[b, t] = item["jong_label"]
            dir_label[b, t] = item["dir_label"]
            has_jong_label[b, t] = item["has_jong_label"]
            compound_label[b, t] = item["compound_label"]

    batch = {
        "cho_bits": cho_bits,
        "jung_bits": jung_bits,
        "jong_bits": jong_bits,
        "cho_mask": cho_mask,
        "jung_mask": jung_mask,
        "jong_mask": jong_mask,
        "slot_valid": slot_valid,
        "control": control,
        "token_mask": token_mask,
        "hangul_mask": hangul_mask,
        "cho_label": cho_label,
        "jung_label": jung_label,
        "jong_label": jong_label,
        "dir_label": dir_label,
        "has_jong_label": has_jong_label,
        "compound_label": compound_label,
    }
    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch


def build_glim2_batch_from_ids(text_ids, positions, tables, seq_len, device=None):
    if len(positions) == 0:
        raise ValueError("positions must not be empty")

    offsets = np.arange(seq_len, dtype=np.int64)
    idx = positions[:, None] + offsets[None, :]
    char_ids = torch.from_numpy(text_ids[idx]).long()

    batch = {k: v[char_ids] for k, v in tables.items()}
    batch["token_mask"] = torch.ones(len(positions), seq_len, dtype=torch.float32)

    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch


def masked_mean(values, mask, dim):
    denom = mask.sum(dim=dim, keepdim=True).clamp_min(1.0)
    return (values * mask.unsqueeze(-1)).sum(dim=dim) / denom


class BitSlotEncoder(nn.Module):
    def __init__(self, slot_size, hidden_dim):
        super().__init__()
        self.slot_size = slot_size
        self.bit_proj = nn.Linear(2, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(slot_size, hidden_dim) * 0.02)
        self.norm = nn.LayerNorm(hidden_dim)
        self.empty_state = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, bits, mask):
        x = torch.stack([bits, mask], dim=-1)
        x = self.bit_proj(x)
        x = x + self.pos_embed.view(1, 1, self.slot_size, -1)
        x = x * mask.unsqueeze(-1)
        pooled = masked_mean(x, mask, dim=2)
        empty = (mask.sum(dim=-1, keepdim=True) == 0).float()
        pooled = pooled + empty * self.empty_state.view(1, 1, -1)
        return self.norm(pooled)


class GLIMEncoder2Filter(nn.Module):
    def __init__(self, hidden_dim=HIDDEN, control_dim=CONTROL_DIM):
        super().__init__()
        self.cho_encoder = BitSlotEncoder(CHO_SLOT_BITS, hidden_dim)
        self.jung_encoder = BitSlotEncoder(JUNG_SLOT_BITS, hidden_dim)
        self.jong_encoder = BitSlotEncoder(JONG_SLOT_BITS, hidden_dim)

        self.control_proj = nn.Sequential(
            nn.Linear(control_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.slot_gate = nn.Sequential(
            nn.Linear(control_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 7 + 3, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, batch):
        cho_state = self.cho_encoder(batch["cho_bits"], batch["cho_mask"])
        jung_state = self.jung_encoder(batch["jung_bits"], batch["jung_mask"])
        jong_state = self.jong_encoder(batch["jong_bits"], batch["jong_mask"])
        control_state = self.control_proj(batch["control"])
        slot_gate = self.slot_gate(batch["control"]) * batch["slot_valid"]

        cho_g = cho_state * slot_gate[..., 0:1]
        jung_g = jung_state * slot_gate[..., 1:2]
        jong_g = jong_state * slot_gate[..., 2:3]

        fused = torch.cat(
            [
                cho_g,
                jung_g,
                jong_g,
                cho_g * jung_g,
                jung_g * jong_g,
                cho_g * jong_g,
                control_state,
                batch["slot_valid"],
            ],
            dim=-1,
        )
        filtered_state = self.norm(self.fuse(fused))
        filtered_state = filtered_state * batch["token_mask"].unsqueeze(-1)

        return {
            "filtered_state": filtered_state,
            "cho_state": cho_g,
            "jung_state": jung_g,
            "jong_state": jong_g,
            "control_state": control_state,
            "slot_gate": slot_gate,
        }


# ============================================================
# [SECTION 3] RWKV MIXER + LM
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


class GLIMEncoder2FilterRWKVLM(nn.Module):
    def __init__(self, vocab_size, hidden_dim=HIDDEN, num_layers=N_LAYERS):
        super().__init__()
        self.filter = GLIMEncoder2Filter(hidden_dim=hidden_dim)
        self.blocks = nn.ModuleList([RWKVBlock(hidden_dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)
        self.probe_cho = nn.Linear(hidden_dim, len(CHOSUNG_LIST))
        self.probe_jung = nn.Linear(hidden_dim, len(JUNGSUNG_LIST))
        self.probe_jong = nn.Linear(hidden_dim, len(JONGSUNG_LIST))
        self.probe_dir = nn.Linear(hidden_dim, NUM_DIR_CLASSES)
        self.probe_has_jong = nn.Linear(hidden_dim, 1)
        self.probe_compound = nn.Linear(hidden_dim, 1)

    def forward(self, batch):
        filt = self.filter(batch)
        probe_state = filt["filtered_state"]
        probe = {
            "cho": self.probe_cho(probe_state),
            "jung": self.probe_jung(probe_state),
            "jong": self.probe_jong(probe_state),
            "direction": self.probe_dir(probe_state),
            "has_jong": self.probe_has_jong(probe_state).squeeze(-1),
            "compound": self.probe_compound(probe_state).squeeze(-1),
        }
        x = probe_state
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.head(x)
        return logits, filt, probe


def unwrap_model(model):
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def choose_existing_checkpoint(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def sanitize_state_dict(state):
    return {k.replace('_orig_mod.', ''): v for k, v in state.items()}


def load_checkpoint_if_possible(model, opt, checkpoint_path, allow_resume=False):
    incoming = torch.load(checkpoint_path, map_location=DEVICE)
    if isinstance(incoming, dict) and 'model_state' in incoming:
        state = sanitize_state_dict(incoming['model_state'])
    else:
        state = sanitize_state_dict(incoming)
    model.load_state_dict(state, strict=False)
    resume = {
        "resumable": False,
        "epoch": 0,
        "next_start": 0,
        "epoch_seed": None,
        "best_val": float("inf"),
        "best_mini_val": float("inf"),
        "mini_no_improve": 0,
    }
    if allow_resume and isinstance(incoming, dict) and 'optimizer_state' in incoming:
        try:
            opt.load_state_dict(incoming['optimizer_state'])
            resume["resumable"] = True
            resume["epoch"] = int(incoming.get("epoch", 0))
            resume["next_start"] = int(incoming.get("next_start", 0))
            resume["epoch_seed"] = incoming.get("epoch_seed")
            resume["best_val"] = float(incoming.get("best_val", float("inf")))
            resume["best_mini_val"] = float(incoming.get("best_mini_val", float("inf")))
            resume["mini_no_improve"] = int(incoming.get("mini_no_improve", 0))
        except Exception as e:
            print(f"[WARN] Optimizer state load skipped: {e}")
    return resume


def try_load_from_candidates(model, opt, paths):
    default_resume = {
        "resumable": False,
        "epoch": 0,
        "next_start": 0,
        "epoch_seed": None,
        "best_val": float("inf"),
        "best_mini_val": float("inf"),
        "mini_no_improve": 0,
    }

    for path in paths:
        if not os.path.exists(path):
            continue
        allow_resume = os.path.abspath(path) == os.path.abspath(LATEST_SAVE_PATH)
        try:
            resume_state = load_checkpoint_if_possible(model, opt, path, allow_resume=allow_resume)
            return path, resume_state
        except Exception as e:
            print(f"[WARN] Checkpoint load failed, skipping: {path} | {type(e).__name__}: {e}")

    return None, default_resume


def save_checkpoint(model, opt, chars, path, epoch=0, next_start=0, epoch_seed=None,
                    best_val=float("inf"), best_mini_val=float("inf"), mini_no_improve=0):
    payload = {
        "model_state": unwrap_model(model).state_dict(),
        "optimizer_state": opt.state_dict(),
        "chars": chars,
        "config": {
            "seq_len": SEQ_LEN,
            "hidden": HIDDEN,
            "n_layers": N_LAYERS,
            "corpus_chars": CORPUS_CHARS,
        },
        "epoch": epoch,
        "next_start": next_start,
        "epoch_seed": epoch_seed,
        "best_val": best_val,
        "best_mini_val": best_mini_val,
        "mini_no_improve": mini_no_improve,
    }
    torch.save(payload, path)


# ============================================================
# [SECTION 4] TRAINING UTILS
# ============================================================
def compute_ce_loss(logits, targets):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    return F.cross_entropy(flat_logits, flat_targets)


def masked_cross_entropy(logits, targets, mask):
    flat_mask = mask.reshape(-1) > 0.5
    if flat_mask.sum().item() == 0:
        return logits.sum() * 0.0
    flat_logits = logits.reshape(-1, logits.size(-1))[flat_mask]
    flat_targets = targets.reshape(-1)[flat_mask]
    return F.cross_entropy(flat_logits, flat_targets)


def masked_bce_with_logits(logits, targets, mask):
    flat_mask = mask.reshape(-1) > 0.5
    if flat_mask.sum().item() == 0:
        return logits.sum() * 0.0
    flat_logits = logits.reshape(-1)[flat_mask]
    flat_targets = targets.reshape(-1)[flat_mask]
    return F.binary_cross_entropy_with_logits(flat_logits, flat_targets)


@torch.no_grad()
def masked_accuracy(logits, targets, mask):
    flat_mask = mask.reshape(-1) > 0.5
    if flat_mask.sum().item() == 0:
        return 0.0
    pred = logits.reshape(-1, logits.size(-1))[flat_mask].argmax(dim=-1)
    gold = targets.reshape(-1)[flat_mask]
    return (pred == gold).float().mean().item()


@torch.no_grad()
def masked_binary_accuracy(logits, targets, mask):
    flat_mask = mask.reshape(-1) > 0.5
    if flat_mask.sum().item() == 0:
        return 0.0
    pred = (torch.sigmoid(logits.reshape(-1)[flat_mask]) >= 0.5).float()
    gold = targets.reshape(-1)[flat_mask]
    return (pred == gold).float().mean().item()


def compute_probe_loss_and_metrics(probe, batch):
    hangul_mask = batch["hangul_mask"] * batch["token_mask"]

    cho_loss = masked_cross_entropy(probe["cho"], batch["cho_label"], hangul_mask)
    jung_loss = masked_cross_entropy(probe["jung"], batch["jung_label"], hangul_mask)
    jong_loss = masked_cross_entropy(probe["jong"], batch["jong_label"], hangul_mask)
    dir_loss = masked_cross_entropy(probe["direction"], batch["dir_label"], hangul_mask)
    has_jong_loss = masked_bce_with_logits(probe["has_jong"], batch["has_jong_label"], hangul_mask)
    compound_loss = masked_bce_with_logits(probe["compound"], batch["compound_label"], hangul_mask)

    probe_loss = cho_loss + jung_loss + jong_loss + dir_loss + has_jong_loss + compound_loss
    metrics = {
        "cho_acc": masked_accuracy(probe["cho"], batch["cho_label"], hangul_mask),
        "jung_acc": masked_accuracy(probe["jung"], batch["jung_label"], hangul_mask),
        "jong_acc": masked_accuracy(probe["jong"], batch["jong_label"], hangul_mask),
        "dir_acc": masked_accuracy(probe["direction"], batch["dir_label"], hangul_mask),
        "has_jong_acc": masked_binary_accuracy(probe["has_jong"], batch["has_jong_label"], hangul_mask),
        "compound_acc": masked_binary_accuracy(probe["compound"], batch["compound_label"], hangul_mask),
        "probe_loss": probe_loss.item(),
    }
    return probe_loss, metrics


@torch.no_grad()
def batch_diagnostics(logits, filt, batch):
    token_mask = batch["token_mask"]
    hangul_mask = batch["hangul_mask"] * token_mask
    active = token_mask.sum().clamp_min(1.0)

    slot_gate = filt["slot_gate"]
    cho_gate = (slot_gate[..., 0] * token_mask).sum() / active
    jung_gate = (slot_gate[..., 1] * token_mask).sum() / active
    jong_gate = (slot_gate[..., 2] * token_mask).sum() / active

    jong_present_mask = batch["slot_valid"][..., 2] * token_mask
    jong_absent_mask = (1.0 - batch["slot_valid"][..., 2]) * hangul_mask
    cho_state_norm = torch.norm(filt["cho_state"], dim=-1)
    jung_state_norm = torch.norm(filt["jung_state"], dim=-1)
    jong_state_norm = torch.norm(filt["jong_state"], dim=-1)
    filtered_norm = torch.norm(filt["filtered_state"], dim=-1)

    if jong_present_mask.sum().item() > 0:
        jong_gate_on = (slot_gate[..., 2] * jong_present_mask).sum() / jong_present_mask.sum()
        jong_live = (jong_state_norm * jong_present_mask).sum() / jong_present_mask.sum()
        jong_norm_on = jong_live
    else:
        jong_gate_on = torch.tensor(0.0, device=DEVICE)
        jong_live = torch.tensor(0.0, device=DEVICE)
        jong_norm_on = torch.tensor(0.0, device=DEVICE)

    if jong_absent_mask.sum().item() > 0:
        jong_gate_off = (slot_gate[..., 2] * jong_absent_mask).sum() / jong_absent_mask.sum()
        jong_leak = (jong_state_norm * jong_absent_mask).sum() / jong_absent_mask.sum()
        jong_norm_off = jong_leak
    else:
        jong_gate_off = torch.tensor(0.0, device=DEVICE)
        jong_leak = torch.tensor(0.0, device=DEVICE)
        jong_norm_off = torch.tensor(0.0, device=DEVICE)

    probs = torch.softmax(logits.float(), dim=-1)
    entropy = -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1)
    entropy = (entropy * token_mask).sum() / active
    filt_norm = (filtered_norm * token_mask).sum() / active
    hangul_ratio = hangul_mask.sum() / active
    cho_norm = (cho_state_norm * token_mask).sum() / active
    jung_norm = (jung_state_norm * token_mask).sum() / active
    jong_norm = (jong_state_norm * token_mask).sum() / active

    return {
        "cho_gate": cho_gate.item(),
        "jung_gate": jung_gate.item(),
        "jong_gate": jong_gate.item(),
        "jong_gate_on": jong_gate_on.item(),
        "jong_gate_off": jong_gate_off.item(),
        "jong_leak": jong_leak.item(),
        "jong_live": jong_live.item(),
        "cho_norm": cho_norm.item(),
        "jung_norm": jung_norm.item(),
        "jong_norm": jong_norm.item(),
        "jong_norm_on": jong_norm_on.item(),
        "jong_norm_off": jong_norm_off.item(),
        "hangul_ratio": hangul_ratio.item(),
        "filt_norm": filt_norm.item(),
        "entropy": entropy.item(),
    }


def build_target_batch(text_ids, positions):
    offsets = np.arange(1, SEQ_LEN + 1, dtype=np.int64)
    arr = text_ids[positions[:, None] + offsets[None, :]]
    return torch.tensor(arr, device=DEVICE)


def build_text_batch(text, positions):
    return [text[pos:pos + SEQ_LEN] for pos in positions]


COMMON_JOSA = {
    "은", "는", "이", "가", "을", "를", "에", "의", "도", "만", "와", "과",
    "로", "으로", "에서", "에게", "께", "한테", "부터", "까지", "보다",
}
COMMON_EOMI = {
    "다", "요", "죠", "네", "고", "며", "면", "서", "자", "나", "지",
    "니다", "습니다", "했다", "한다", "하다", "하며", "해서", "해요", "아요",
    "어요", "였다", "이다", "된다", "되고", "겠다",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    return sum(p.numel() for p in unwrap_model(model).parameters())


def build_lex_stats(text):
    clean = ''.join(ch if (is_hangul_syllable(ch) or ch == ' ') else ' ' for ch in text)
    words = [w for w in clean.split() if len(w) >= 2]
    word_counter = Counter(words)
    word_set = {w for w, c in word_counter.items() if c >= 2}
    ending1 = Counter(w[-1:] for w in words)
    ending2 = Counter(w[-2:] for w in words if len(w) >= 2)
    bigram_set = {
        clean[i:i + 2]
        for i in range(len(clean) - 1)
        if ' ' not in clean[i:i + 2]
    }
    trigram_set = {
        clean[i:i + 3]
        for i in range(len(clean) - 2)
        if ' ' not in clean[i:i + 3]
    }
    return {
        "word_set": word_set,
        "ending1": ending1,
        "ending2": ending2,
        "bigram_set": bigram_set,
        "trigram_set": trigram_set,
    }


def unknown_ngram_ratios(word, lex_stats):
    if len(word) < 2:
        return 0.0, 0.0
    bigrams = [word[i:i + 2] for i in range(len(word) - 1)]
    trigrams = [word[i:i + 3] for i in range(len(word) - 2)]
    bad_bigram = sum(bg not in lex_stats["bigram_set"] for bg in bigrams)
    bad_trigram = sum(tg not in lex_stats["trigram_set"] for tg in trigrams)
    bigram_ratio = bad_bigram / max(len(bigrams), 1)
    trigram_ratio = bad_trigram / max(len(trigrams), 1) if trigrams else 0.0
    return bigram_ratio, trigram_ratio


def hangul_validity_rate(text):
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return 0.0
    valid = sum(1 for ch in chars if is_hangul_syllable(ch))
    return valid / len(chars)


def heuristic_fake_word_rate(text, lex_stats):
    words = [w for w in text.split() if len(w) >= 2]
    if not words:
        return 0.0
    bad = 0
    for word in words:
        if word in lex_stats["word_set"]:
            continue
        bigram_ratio, trigram_ratio = unknown_ngram_ratios(word, lex_stats)
        ending_ok = (
            lex_stats["ending1"].get(word[-1:], 0) >= 3 or
            lex_stats["ending2"].get(word[-2:], 0) >= 3
        )
        if bigram_ratio >= 0.34 or trigram_ratio >= 0.50 or not ending_ok:
            bad += 1
    return bad / len(words)


def heuristic_josa_eomi_stability(text, lex_stats):
    words = [w for w in text.split() if len(w) >= 2]
    if not words:
        return 0.0
    stable = 0
    for word in words:
        if word in lex_stats["word_set"]:
            stable += 1
            continue
        suffix1 = word[-1:]
        suffix2 = word[-2:] if len(word) >= 2 else ""
        suffix3 = word[-3:] if len(word) >= 3 else ""
        if suffix1 in COMMON_JOSA or suffix2 in COMMON_JOSA:
            stable += 1
            continue
        if suffix1 in COMMON_EOMI or suffix2 in COMMON_EOMI or suffix3 in COMMON_EOMI:
            stable += 1
            continue
        if (
            lex_stats["ending1"].get(suffix1, 0) >= 3 or
            lex_stats["ending2"].get(suffix2, 0) >= 3
        ):
            stable += 1
    return stable / len(words)


def sample_next_index(logits_row, temperature=1.0, top_k=40):
    logits_row = logits_row.float()
    if temperature <= 0:
        return logits_row.argmax(dim=-1).item()
    logits_row = logits_row / temperature
    if top_k is not None and 0 < top_k < logits_row.numel():
        vals, idx = torch.topk(logits_row, k=top_k)
        probs = torch.softmax(vals, dim=-1)
        return idx[torch.multinomial(probs, 1).item()].item()
    probs = torch.softmax(logits_row, dim=-1)
    return torch.multinomial(probs, 1).item()


@torch.no_grad()
def generate_text(model, prompt, char_cache, idx2char):
    text = prompt
    for _ in range(GEN_MAX_NEW_TOKENS):
        window = text[-SEQ_LEN:]
        batch = build_glim2_batch_from_cache([window], char_cache, SEQ_LEN, device=DEVICE)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(DEVICE.type == 'cuda')):
            logits, _, _ = model(batch)
        last_pos = max(min(len(window), SEQ_LEN) - 1, 0)
        next_id = sample_next_index(logits[0, last_pos], GEN_TEMPERATURE, GEN_TOP_K)
        next_ch = idx2char.get(next_id, ' ')
        if next_id == 0:
            next_ch = ' '
        text += next_ch
    return text


@torch.no_grad()
def run_public_eval(model, text_ids, positions, char_tables, char_cache, idx2char, lex_stats, max_samples=None):
    model.eval()
    if max_samples is not None:
        positions = positions[:max_samples]

    if DEVICE.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    val_loss = 0.0
    val_probe_total = 0.0
    val_count = 0
    token_count = 0
    probe_hist = []
    diag_hist = []

    t0 = time.time()
    for start in range(0, len(positions), BATCH_SIZE):
        batch_positions = positions[start:start + BATCH_SIZE]
        batch = build_glim2_batch_from_ids(text_ids, batch_positions, char_tables, SEQ_LEN, device=DEVICE)
        targets = build_target_batch(text_ids, batch_positions)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(DEVICE.type == 'cuda')):
            logits, filt, probe = model(batch)
            ce_loss = compute_ce_loss(logits, targets)
            probe_loss, probe_metrics = compute_probe_loss_and_metrics(probe, batch)

        val_loss += ce_loss.item()
        val_probe_total += probe_loss.item()
        val_count += 1
        token_count += len(batch_positions) * SEQ_LEN
        probe_hist.append(probe_metrics)
        diag_hist.append(batch_diagnostics(logits, filt, batch))

    fake_word_rates = []
    hangul_validities = []
    josa_eomi_scores = []
    samples = []
    for seed in PUBLIC_EVAL_SEEDS:
        set_seed(seed)
        for prompt in PROMPTS:
            out = generate_text(model, prompt, char_cache, idx2char)
            fake_word_rates.append(heuristic_fake_word_rate(out, lex_stats))
            hangul_validities.append(hangul_validity_rate(out))
            josa_eomi_scores.append(heuristic_josa_eomi_stability(out, lex_stats))
            if seed == PUBLIC_EVAL_SEEDS[0]:
                samples.append((prompt, out))

    avg_val = val_loss / max(val_count, 1)
    avg_probe = val_probe_total / max(val_count, 1)
    avg_probe_metrics = {
        k: sum(d[k] for d in probe_hist) / max(len(probe_hist), 1)
        for k in probe_hist[0].keys()
    }
    avg_diag = {
        k: sum(d[k] for d in diag_hist) / max(len(diag_hist), 1)
        for k in diag_hist[0].keys()
    }

    return {
        "loss": avg_val,
        "probe": avg_probe,
        "bpc": avg_val / math.log(2),
        "ppl": math.exp(min(avg_val, 20)),
        "metrics": avg_probe_metrics,
        "diag": avg_diag,
        "fake_word_rate": sum(fake_word_rates) / max(len(fake_word_rates), 1),
        "hangul_validity_rate": sum(hangul_validities) / max(len(hangul_validities), 1),
        "josa_eomi_stability": sum(josa_eomi_scores) / max(len(josa_eomi_scores), 1),
        "throughput_tps": token_count / max(time.time() - t0, 1e-8),
        "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024 * 1024) if DEVICE.type == 'cuda' else 0.0,
        "params": count_parameters(model),
        "samples": samples,
    }


def append_public_eval_history(epoch, batch_idx, public_eval):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    exists = os.path.exists(PUBLIC_EVAL_CSV_PATH)
    with open(PUBLIC_EVAL_CSV_PATH, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow([
                "epoch", "batch_idx", "params",
                "loss", "probe", "bpc", "ppl",
                "cho_acc", "jung_acc", "jong_acc",
                "dir_acc", "has_jong_acc", "compound_acc",
                "j_leak", "j_live",
                "fake_word_rate", "hangul_validity_rate", "josa_eomi_stability",
                "throughput_tps", "peak_vram_mb",
            ])
        writer.writerow([
            epoch,
            batch_idx,
            public_eval["params"],
            public_eval["loss"],
            public_eval["probe"],
            public_eval["bpc"],
            public_eval["ppl"],
            public_eval["metrics"]["cho_acc"],
            public_eval["metrics"]["jung_acc"],
            public_eval["metrics"]["jong_acc"],
            public_eval["metrics"]["dir_acc"],
            public_eval["metrics"]["has_jong_acc"],
            public_eval["metrics"]["compound_acc"],
            public_eval["diag"]["jong_leak"],
            public_eval["diag"]["jong_live"],
            public_eval["fake_word_rate"],
            public_eval["hangul_validity_rate"],
            public_eval["josa_eomi_stability"],
            public_eval["throughput_tps"],
            public_eval["peak_vram_mb"],
        ])

    lines = []
    lines.append("# GLIM Train Eval Public Metrics")
    lines.append("")
    lines.append(f"- epoch: `{epoch}`")
    lines.append(f"- batch_idx: `{batch_idx}`")
    lines.append(f"- params: `{public_eval['params']:,}`")
    lines.append(f"- loss / probe / bpc / ppl: `{public_eval['loss']:.4f} / {public_eval['probe']:.4f} / {public_eval['bpc']:.4f} / {public_eval['ppl']:.2f}`")
    lines.append(f"- cho/jung/jong: `{public_eval['metrics']['cho_acc']:.4f} / {public_eval['metrics']['jung_acc']:.4f} / {public_eval['metrics']['jong_acc']:.4f}`")
    lines.append(f"- dir/has/comp: `{public_eval['metrics']['dir_acc']:.4f} / {public_eval['metrics']['has_jong_acc']:.4f} / {public_eval['metrics']['compound_acc']:.4f}`")
    lines.append(f"- jleak / jlive: `{public_eval['diag']['jong_leak']:.4f} / {public_eval['diag']['jong_live']:.4f}`")
    lines.append(f"- fake_word_rate: `{public_eval['fake_word_rate']:.4f}`")
    lines.append(f"- hangul_validity_rate: `{public_eval['hangul_validity_rate']:.4f}`")
    lines.append(f"- josa_eomi_stability: `{public_eval['josa_eomi_stability']:.4f}`")
    lines.append(f"- throughput_tps: `{public_eval['throughput_tps']:.2f}`")
    lines.append(f"- peak_vram_mb: `{public_eval['peak_vram_mb']:.2f}`")
    lines.append(f"- delta_vs_ref_bpc(3.3925): `{public_eval['bpc'] - REFERENCE_BASELINE_BPC:+.4f}`")
    lines.append("")
    lines.append("## Samples")
    lines.append("")
    for prompt, sample in public_eval["samples"]:
        lines.append(f"- Prompt: `{prompt}`")
        lines.append("")
        lines.append("```text")
        lines.append(sample)
        lines.append("```")
        lines.append("")

    with open(PUBLIC_EVAL_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


@torch.no_grad()
def run_validation(model, text_ids, positions, char_tables, max_samples=None):
    model.eval()
    if max_samples is not None:
        positions = positions[:max_samples]

    val_loss = 0.0
    val_probe_total = 0.0
    val_count = 0
    val_probe_metrics = {
        "cho_acc": 0.0,
        "jung_acc": 0.0,
        "jong_acc": 0.0,
        "dir_acc": 0.0,
        "has_jong_acc": 0.0,
        "compound_acc": 0.0,
    }

    for start in range(0, len(positions), BATCH_SIZE):
        batch_positions = positions[start:start + BATCH_SIZE]
        batch = build_glim2_batch_from_ids(text_ids, batch_positions, char_tables, SEQ_LEN, device=DEVICE)
        targets = build_target_batch(text_ids, batch_positions)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(DEVICE.type == 'cuda')):
            logits, _, probe = model(batch)
            loss = compute_ce_loss(logits, targets)
            probe_loss, probe_metrics = compute_probe_loss_and_metrics(probe, batch)

        val_loss += loss.item()
        val_probe_total += probe_loss.item()
        for key in val_probe_metrics:
            val_probe_metrics[key] += probe_metrics[key]
        val_count += 1

    avg_val = val_loss / max(val_count, 1)
    avg_val_probe = val_probe_total / max(val_count, 1)
    for key in val_probe_metrics:
        val_probe_metrics[key] /= max(val_count, 1)

    return {
        "loss": avg_val,
        "probe": avg_val_probe,
        "bpc": avg_val / math.log(2),
        "ppl": math.exp(min(avg_val, 20)),
        "metrics": val_probe_metrics,
    }


def maybe_disconnect_runtime():
    if not AUTO_DISCONNECT:
        return
    try:
        from google.colab import runtime
        print("실험이 완료되었습니다. 과금 방지를 위해 런타임 연결을 해제합니다...")
        runtime.unassign()
    except Exception as e:
        print(f"[INFO] Runtime auto-disconnect skipped: {e}")


# ============================================================
# [SECTION 5] MAIN TRAINING
# ============================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    assert os.path.exists(CORPUS_PATH), f"Missing corpus file: {CORPUS_PATH}"

    with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
        text = f.read(CORPUS_CHARS)

    chars = sorted(set(text))
    char2idx = {c: i + 1 for i, c in enumerate(chars)}
    char2idx['<UNK>'] = 0
    idx2char = {i: c for c, i in char2idx.items()}
    text_ids = np.fromiter((char2idx.get(c, 0) for c in text), dtype=np.int64, count=len(text))

    char_tables = build_char_tables(chars)
    char_cache = build_char_cache(chars)
    lex_stats = build_lex_stats(text)
    print(f"[Cache] Char tables built! V={len(char2idx)}, control_dim={CONTROL_DIM}")
    print(f"[Lex] words={len(lex_stats['word_set'])} | ending1={len(lex_stats['ending1'])} | ending2={len(lex_stats['ending2'])}")

    n_total = len(text) - SEQ_LEN
    split = int(n_total * 0.9)
    train_positions = np.arange(split, dtype=np.int64)
    val_positions = np.arange(split, n_total, dtype=np.int64)

    model = GLIMEncoder2FilterRWKVLM(len(char2idx)).to(DEVICE)

    if USE_COMPILE and hasattr(torch, "compile"):
        model = torch.compile(model)
        print("[Compile] torch.compile enabled")

    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    checkpoint_path, resume_state = try_load_from_candidates(model, opt, LOAD_PATHS)
    if checkpoint_path is not None:
        print(f"[Checkpoint] Loaded: {checkpoint_path}")
        if resume_state["resumable"]:
            print(
                f"[Resume] epoch={resume_state['epoch'] + 1} | "
                f"next_start={resume_state['next_start']:,} | "
                f"best_val={resume_state['best_val']:.4f} | "
                f"best_mini={resume_state['best_mini_val']:.4f}"
            )
        else:
            print("[WarmStart] model_state only | optimizer reset | next_start=0")
    else:
        print("[WARN] No prior checkpoint found; training starts from scratch.")

    n_train_batches = math.ceil(len(train_positions) / BATCH_SIZE)
    n_val_batches = math.ceil(len(val_positions) / BATCH_SIZE)

    print(f"[Start] GLIM Encoder2 Filter Train+Eval -> RWKV LM + Public Metrics")
    print(f"   Params: {sum(p.numel() for p in unwrap_model(model).parameters()):,}")
    print(f"   Train: {len(train_positions):,} | Val: {len(val_positions):,} | Train Batches/EP: {n_train_batches:,}")
    print(f"   SEQ_LEN: {SEQ_LEN} | BATCH: {BATCH_SIZE} | HIDDEN: {HIDDEN} | LAYERS: {N_LAYERS}")
    print(f"   Front-end: Filter OK | Context: RWKV OK | Probe Alpha: {PROBE_ALPHA:.2f} | BF16: OK | Checkpoint: OK")
    print(f"   MiniVal every: {MINI_VAL_EVERY} | PublicEval every: {PUBLIC_EVAL_EVERY} | Ref BPC: {REFERENCE_BASELINE_BPC:.4f}\n")

    best_val = resume_state["best_val"]
    best_mini_val = resume_state["best_mini_val"]
    mini_no_improve = resume_state["mini_no_improve"]
    start_epoch = resume_state["epoch"] if resume_state["resumable"] else 0
    stop_training = False

    for ep in range(start_epoch, EPOCHS):
        t0 = time.time()
        model.train()
        total_ce = 0.0
        total_probe = 0.0
        count = 0

        if resume_state["resumable"] and ep == start_epoch and resume_state["next_start"] > 0 and resume_state["epoch_seed"] is not None:
            epoch_seed = int(resume_state["epoch_seed"])
            start_offset = int(resume_state["next_start"])
        else:
            epoch_seed = int(np.random.randint(0, 2**31 - 1))
            start_offset = 0
        epoch_train_positions = np.random.default_rng(epoch_seed).permutation(train_positions)

        for start in range(start_offset, len(epoch_train_positions), BATCH_SIZE):
            batch_positions = epoch_train_positions[start:start + BATCH_SIZE]
            batch = build_glim2_batch_from_ids(text_ids, batch_positions, char_tables, SEQ_LEN, device=DEVICE)
            targets = build_target_batch(text_ids, batch_positions)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(DEVICE.type == 'cuda')):
                logits, filt, probe = model(batch)
                ce_loss = compute_ce_loss(logits, targets)
                probe_loss, probe_metrics = compute_probe_loss_and_metrics(probe, batch)
                loss = ce_loss + PROBE_ALPHA * probe_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()

            total_ce += ce_loss.item()
            total_probe += probe_loss.item()
            count += 1

            batch_idx = start // BATCH_SIZE
            if batch_idx % LOG_EVERY == 0:
                diag = batch_diagnostics(logits, filt, batch)
                print(
                    f"EP {ep+1} | Batch {batch_idx}/{n_train_batches} | "
                    f"CE: {ce_loss.item():.4f} | PPL: {math.exp(min(ce_loss.item(), 20)):.2f} | "
                    f"Probe: {probe_loss.item():.4f} | "
                    f"Cho/Jung/Jong: {probe_metrics['cho_acc']:.2f}/{probe_metrics['jung_acc']:.2f}/{probe_metrics['jong_acc']:.2f} | "
                    f"Dir/Has/Comp: {probe_metrics['dir_acc']:.2f}/{probe_metrics['has_jong_acc']:.2f}/{probe_metrics['compound_acc']:.2f} | "
                    f"Gate C/J/K: {diag['cho_gate']:.2f}/{diag['jung_gate']:.2f}/{diag['jong_gate']:.2f} | "
                    f"JG(on/off): {diag['jong_gate_on']:.2f}/{diag['jong_gate_off']:.2f} | "
                    f"Norm C/J/K: {diag['cho_norm']:.2f}/{diag['jung_norm']:.2f}/{diag['jong_norm']:.2f} | "
                    f"JNorm(on/off): {diag['jong_norm_on']:.2f}/{diag['jong_norm_off']:.2f} | "
                    f"JLeak: {diag['jong_leak']:.3f} | JLive: {diag['jong_live']:.3f} | "
                    f"Hangul: {diag['hangul_ratio']:.2f} | FNorm: {diag['filt_norm']:.2f} | Ent: {diag['entropy']:.2f}"
                )

            should_save = ((batch_idx + 1) % SAVE_EVERY == 0)
            should_mini_val = ((batch_idx + 1) % MINI_VAL_EVERY == 0)

            if should_save:
                next_start = min(start + BATCH_SIZE, len(epoch_train_positions))
                save_checkpoint(
                    model,
                    opt,
                    chars,
                    LATEST_SAVE_PATH,
                    epoch=ep,
                    next_start=next_start,
                    epoch_seed=epoch_seed,
                    best_val=best_val,
                    best_mini_val=best_mini_val,
                    mini_no_improve=mini_no_improve,
                )

            if should_mini_val:
                next_start = min(start + BATCH_SIZE, len(epoch_train_positions))
                mini = run_validation(model, text_ids, val_positions, char_tables, max_samples=MINI_VAL_SAMPLES)
                print(
                    f"[MiniVal] EP {ep+1} | Batch {batch_idx}/{n_train_batches} | "
                    f"Loss: {mini['loss']:.4f} | Probe: {mini['probe']:.4f} | "
                    f"PPL: {mini['ppl']:.2f} | BPC: {mini['bpc']:.4f} | "
                    f"Cho/Jung/Jong: {mini['metrics']['cho_acc']:.2f}/{mini['metrics']['jung_acc']:.2f}/{mini['metrics']['jong_acc']:.2f} | "
                    f"Dir/Has/Comp: {mini['metrics']['dir_acc']:.2f}/{mini['metrics']['has_jong_acc']:.2f}/{mini['metrics']['compound_acc']:.2f}"
                )
                if mini["loss"] < best_mini_val:
                    best_mini_val = mini["loss"]
                    mini_no_improve = 0
                    save_checkpoint(
                        model,
                        opt,
                        chars,
                        BEST_MINI_SAVE_PATH,
                        epoch=ep,
                        next_start=next_start,
                        epoch_seed=epoch_seed,
                        best_val=best_val,
                        best_mini_val=best_mini_val,
                        mini_no_improve=mini_no_improve,
                    )
                    print(f"[Save] Best mini-val model saved! (Mini Loss: {best_mini_val:.4f})")
                else:
                    mini_no_improve += 1
                    print(f"[MiniVal] no-improve count: {mini_no_improve}/{EARLY_STOP_MINI_PATIENCE}")
                    if mini_no_improve >= EARLY_STOP_MINI_PATIENCE:
                        print("[EarlyStop] Mini-val patience exceeded. Stopping after full validation.")
                        stop_training = True
                        model.train()
                        break
                model.train()

            should_public_eval = ((batch_idx + 1) % PUBLIC_EVAL_EVERY == 0)
            if should_public_eval:
                public_eval = run_public_eval(
                    model,
                    text_ids,
                    val_positions,
                    char_tables,
                    char_cache,
                    idx2char,
                    lex_stats,
                    max_samples=PUBLIC_EVAL_VAL_SAMPLES,
                )
                append_public_eval_history(ep + 1, batch_idx, public_eval)
                print(
                    f"[PublicEval] EP {ep+1} | Batch {batch_idx}/{n_train_batches} | "
                    f"BPC: {public_eval['bpc']:.4f} | "
                    f"Cho/Jung/Jong: {public_eval['metrics']['cho_acc']:.2f}/{public_eval['metrics']['jung_acc']:.2f}/{public_eval['metrics']['jong_acc']:.2f} | "
                    f"Dir/Has/Comp: {public_eval['metrics']['dir_acc']:.2f}/{public_eval['metrics']['has_jong_acc']:.2f}/{public_eval['metrics']['compound_acc']:.2f} | "
                    f"JLeak: {public_eval['diag']['jong_leak']:.3f} | "
                    f"Fake: {public_eval['fake_word_rate']:.3f} | "
                    f"HangulValid: {public_eval['hangul_validity_rate']:.3f} | "
                    f"Josa/Eomi: {public_eval['josa_eomi_stability']:.3f} | "
                    f"TPS: {public_eval['throughput_tps']:.1f} | "
                    f"VRAM: {public_eval['peak_vram_mb']:.1f}MB | "
                    f"dBPC(ref): {public_eval['bpc'] - REFERENCE_BASELINE_BPC:+.4f}"
                )
                model.train()

        avg_train_ce = total_ce / max(count, 1)
        avg_train_probe = total_probe / max(count, 1)
        full_val = run_validation(model, text_ids, val_positions, char_tables)
        avg_val = full_val["loss"]
        avg_val_probe = full_val["probe"]
        val_bpc = full_val["bpc"]
        val_probe_metrics = full_val["metrics"]

        print(
            f"[EP] EP {ep+1} | Train CE: {avg_train_ce:.4f} | Train Probe: {avg_train_probe:.4f} | "
            f"Val Loss: {avg_val:.4f} | Val Probe: {avg_val_probe:.4f} | Val PPL: {math.exp(min(avg_val, 20)):.2f} | "
            f"Val BPC: {val_bpc:.4f} | "
            f"Val Cho/Jung/Jong: {val_probe_metrics['cho_acc']:.2f}/{val_probe_metrics['jung_acc']:.2f}/{val_probe_metrics['jong_acc']:.2f} | "
            f"Val Dir/Has/Comp: {val_probe_metrics['dir_acc']:.2f}/{val_probe_metrics['has_jong_acc']:.2f}/{val_probe_metrics['compound_acc']:.2f} | "
            f"Time: {time.time() - t0:.1f}s"
        )

        if avg_val < best_val:
            best_val = avg_val
            save_checkpoint(
                model,
                opt,
                chars,
                SAVE_PATH,
                epoch=ep + 1,
                next_start=0,
                epoch_seed=None,
                best_val=best_val,
                best_mini_val=best_mini_val,
                mini_no_improve=mini_no_improve,
            )
            print(f"[Save] Best model saved! (Val Loss: {best_val:.4f})")

        save_checkpoint(
            model,
            opt,
            chars,
            LATEST_SAVE_PATH,
            epoch=ep + 1,
            next_start=0,
            epoch_seed=None,
            best_val=best_val,
            best_mini_val=best_mini_val,
            mini_no_improve=mini_no_improve,
        )

        public_eval = run_public_eval(
            model,
            text_ids,
            val_positions,
            char_tables,
            char_cache,
            idx2char,
            lex_stats,
            max_samples=PUBLIC_EVAL_VAL_SAMPLES,
        )
        append_public_eval_history(ep + 1, n_train_batches - 1, public_eval)
        print(
            f"[PublicEval][EP END] EP {ep+1} | "
            f"BPC: {public_eval['bpc']:.4f} | "
            f"Cho/Jung/Jong: {public_eval['metrics']['cho_acc']:.2f}/{public_eval['metrics']['jung_acc']:.2f}/{public_eval['metrics']['jong_acc']:.2f} | "
            f"Dir/Has/Comp: {public_eval['metrics']['dir_acc']:.2f}/{public_eval['metrics']['has_jong_acc']:.2f}/{public_eval['metrics']['compound_acc']:.2f} | "
            f"JLeak: {public_eval['diag']['jong_leak']:.3f} | "
            f"Fake: {public_eval['fake_word_rate']:.3f} | "
            f"HangulValid: {public_eval['hangul_validity_rate']:.3f} | "
            f"Josa/Eomi: {public_eval['josa_eomi_stability']:.3f} | "
            f"TPS: {public_eval['throughput_tps']:.1f} | "
            f"VRAM: {public_eval['peak_vram_mb']:.1f}MB | "
            f"dBPC(ref): {public_eval['bpc'] - REFERENCE_BASELINE_BPC:+.4f}"
        )

        resume_state["resumable"] = False

        if stop_training:
            break

    print(f"\n[Done] Best Val Loss: {best_val:.4f} | BPC: {best_val / math.log(2):.4f}")
    print(f"[Reports] CSV: {PUBLIC_EVAL_CSV_PATH}")
    print(f"[Reports] MD : {PUBLIC_EVAL_MD_PATH}")
    maybe_disconnect_runtime()


if __name__ == "__main__":
    main()
