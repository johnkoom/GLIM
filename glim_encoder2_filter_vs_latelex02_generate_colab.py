"""
GLIM Encoder2 Filter-vs-LateLex02 Generation Compare (Colab)
============================================================

Purpose:
- Compare sample quality between:
  1. filter -> RWKV
  2. latelex02(filter + raw58 late lexical mix) -> RWKV
- Run after EP1 so we can inspect real text quality, not just CE/PPL.

Notes:
- This file is standalone for Colab copy/paste use.
- If one checkpoint is missing, it will warn and run the other one.
"""

import os
import math
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from google.colab import drive
    drive.mount("/content/drive")
except Exception:
    print("[WARN] google.colab unavailable; skipping Drive mount.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


# ============================================================
# [SECTION 0] CONFIG
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CORPUS_PATH = "/content/drive/MyDrive/korean_corpus.txt"
FILTER_CKPT_PATH = "/content/drive/MyDrive/glim_encoder2_filter_rwkv_lm_diag.pt"
LATELEX02_CKPT_PATH = "/content/drive/MyDrive/glim_encoder2_hybrid_latelex_02_rwkv_lm_diag.pt"

SEQ_LEN = 32
HIDDEN = 512
N_LAYERS = 6
MAX_NEW_TOKENS = 160
TEMPERATURE = 0.8
TOP_K = 40
USE_BF16 = True

PROMPTS = [
    "\ubd04\ube44\uac00 \ub0b4\ub9ac\ub294 \uc800\ub141,",
    "\ucc3d\ubb38\uc5d0 \ub9fa\ud78c \ubb3c\ubc29\uc6b8\uc774",
    "\uc11c\uc6b8\uc758 \uc0c8\ubcbd \uc9c0\ud558\ucca0\uc740",
    "\ub108 \uc5c6\ub294 \ubc29 \uc548\uc5d0\uc11c",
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
    "ㄱ": X + Y,
    "ㄲ": X + Y + X + Y,
    "ㄴ": Y + X,
    "ㄷ": X + Y + X,
    "ㄸ": X + Y + X + X + Y + X,
    "ㄹ": X + Y + X + Y + X,
    "ㅁ": Y + X + Y + X,
    "ㅂ": Y + Y + X + X,
    "ㅃ": Y + Y + X + X + Y + Y + X + X,
    "ㅅ": Y + Y,
    "ㅆ": Y + Y + Y + Y,
    "ㅇ": O,
    "ㅈ": X + Y + Y,
    "ㅉ": X + Y + Y + X + Y + Y,
    "ㅊ": Y + X + Y + Y,
    "ㅋ": X + X + Y,
    "ㅌ": X + Y + X + X,
    "ㅍ": X + Y + Y + X,
    "ㅎ": Y + X + O,
}

COMPOUND_JONG_BITS = {
    "ㄳ": CONSONANT_BITS["ㄱ"] + CONSONANT_BITS["ㅅ"],
    "ㄵ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅈ"],
    "ㄶ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅎ"],
    "ㄺ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㄱ"],
    "ㄻ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅁ"],
    "ㄼ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅂ"],
    "ㄽ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅅ"],
    "ㄾ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅌ"],
    "ㄿ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅍ"],
    "ㅀ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅎ"],
    "ㅄ": CONSONANT_BITS["ㅂ"] + CONSONANT_BITS["ㅅ"],
}

VOWEL_BITS = {
    "ㅏ": Y + DIR_RIGHT,
    "ㅐ": Y + DIR_RIGHT + Y,
    "ㅑ": Y + DIR_RIGHT + Y + DIR_RIGHT,
    "ㅒ": Y + DIR_RIGHT + Y + DIR_RIGHT + Y,
    "ㅓ": Y + DIR_LEFT,
    "ㅔ": Y + DIR_LEFT + Y,
    "ㅕ": Y + DIR_LEFT + Y + DIR_LEFT,
    "ㅖ": Y + DIR_LEFT + Y + DIR_LEFT + Y,
    "ㅗ": X + DIR_UP,
    "ㅘ": X + DIR_UP + Y + DIR_RIGHT,
    "ㅙ": X + DIR_UP + Y + DIR_RIGHT + Y,
    "ㅚ": X + DIR_UP + Y,
    "ㅛ": X + DIR_UP + X + DIR_UP,
    "ㅜ": X + DIR_DOWN,
    "ㅝ": X + DIR_DOWN + Y + DIR_LEFT,
    "ㅞ": X + DIR_DOWN + Y + DIR_LEFT + Y,
    "ㅟ": X + DIR_DOWN + Y,
    "ㅠ": X + DIR_DOWN + X + DIR_DOWN,
    "ㅡ": X,
    "ㅢ": X + Y,
    "ㅣ": Y,
}

CHOSUNG_LIST = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ",
    "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
JUNGSUNG_LIST = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]
JONGSUNG_LIST = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]

CHO_SLOT_BITS = 16
JUNG_SLOT_BITS = 10
JONG_SLOT_BITS = 18
CHO_LEN_BITS = 5
JUNG_LEN_BITS = 4
JONG_LEN_BITS = 5
RAW_BITS = CHO_LEN_BITS + CHO_SLOT_BITS + JUNG_LEN_BITS + JUNG_SLOT_BITS + JONG_LEN_BITS + JONG_SLOT_BITS

PAD_CHAR = "\0"
OTHER_FALLBACK_CHAR = "A"

DIR_NONE_ID = 0
DIR_UP_ID = 1
DIR_DOWN_ID = 2
DIR_LEFT_ID = 3
DIR_RIGHT_ID = 4
NUM_DIR_CLASSES = 5

CHAR_TYPE_PAD = 0
CHAR_TYPE_HANGUL = 1
CHAR_TYPE_SPACE = 2
CHAR_TYPE_PUNCT = 3
CHAR_TYPE_OTHER = 4
NUM_CHAR_TYPES = 5
CONTROL_DIM = 16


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
    return bits.ljust(slot_size, "0")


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


def dominant_direction_id(jung):
    if jung in {"ㅗ", "ㅘ", "ㅙ", "ㅚ", "ㅛ"}:
        return DIR_UP_ID
    if jung in {"ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ"}:
        return DIR_DOWN_ID
    if jung in {"ㅓ", "ㅔ", "ㅕ", "ㅖ"}:
        return DIR_LEFT_ID
    if jung in {"ㅏ", "ㅐ", "ㅑ", "ㅒ"}:
        return DIR_RIGHT_ID
    return DIR_NONE_ID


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


def raw58_tensor_for_char(char):
    if not is_hangul_syllable(char):
        return torch.zeros(RAW_BITS, dtype=torch.float32)
    bits = encode_syllable_glim2(char)
    return torch.tensor([1.0 if ch == "1" else 0.0 for ch in bits], dtype=torch.float32)


def build_control_vector(cho_len, jung_len, jong_len, has_jong, is_compound_jong, is_hangul, dir_id, ctype_id):
    dir_onehot = torch.zeros(NUM_DIR_CLASSES, dtype=torch.float32)
    dir_onehot[dir_id] = 1.0
    char_type = torch.zeros(NUM_CHAR_TYPES, dtype=torch.float32)
    char_type[ctype_id] = 1.0
    base = torch.tensor([cho_len, jung_len, jong_len, has_jong, is_compound_jong, is_hangul], dtype=torch.float32)
    return torch.cat([base, dir_onehot, char_type], dim=0)


def bit_string_to_tensor(bit_string, slot_size):
    values = [1.0 if ch == "1" else 0.0 for ch in bit_string[:slot_size]]
    if len(values) < slot_size:
        values.extend([0.0] * (slot_size - len(values)))
    return torch.tensor(values, dtype=torch.float32)


def mask_from_length(length, slot_size):
    mask = torch.zeros(slot_size, dtype=torch.float32)
    if length > 0:
        mask[:length] = 1.0
    return mask


def parse_glim2_bits(bits):
    offset = 0
    cho_len = bits_to_int(bits[offset:offset + CHO_LEN_BITS]); offset += CHO_LEN_BITS
    cho_slot = bits[offset:offset + CHO_SLOT_BITS]; offset += CHO_SLOT_BITS
    jung_len = bits_to_int(bits[offset:offset + JUNG_LEN_BITS]); offset += JUNG_LEN_BITS
    jung_slot = bits[offset:offset + JUNG_SLOT_BITS]; offset += JUNG_SLOT_BITS
    jong_len = bits_to_int(bits[offset:offset + JONG_LEN_BITS]); offset += JONG_LEN_BITS
    jong_slot = bits[offset:offset + JONG_SLOT_BITS]
    return {
        "cho_bits": bit_string_to_tensor(cho_slot, CHO_SLOT_BITS),
        "jung_bits": bit_string_to_tensor(jung_slot, JUNG_SLOT_BITS),
        "jong_bits": bit_string_to_tensor(jong_slot, JONG_SLOT_BITS),
        "cho_mask": mask_from_length(cho_len, CHO_SLOT_BITS),
        "jung_mask": mask_from_length(jung_len, JUNG_SLOT_BITS),
        "jong_mask": mask_from_length(jong_len, JONG_SLOT_BITS),
        "control": build_control_vector(
            cho_len / CHO_SLOT_BITS,
            jung_len / JUNG_SLOT_BITS,
            jong_len / JONG_SLOT_BITS,
            1.0 if jong_len > 0 else 0.0,
            0.0,
            1.0,
            DIR_NONE_ID,
            CHAR_TYPE_HANGUL,
        ),
        "slot_valid": torch.tensor([1.0, 1.0, 1.0 if jong_len > 0 else 0.0], dtype=torch.float32),
    }


def filter_item_for_char(char):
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
        }

    bits = encode_syllable_glim2(char)
    parsed = parse_glim2_bits(bits)
    _, jung, jong = decompose_syllable(char)
    dir_id = dominant_direction_id(jung)
    parsed["control"] = build_control_vector(
        parsed["cho_mask"].sum().item() / CHO_SLOT_BITS,
        parsed["jung_mask"].sum().item() / JUNG_SLOT_BITS,
        parsed["jong_mask"].sum().item() / JONG_SLOT_BITS,
        1.0 if jong else 0.0,
        1.0 if jong in COMPOUND_JONG_BITS else 0.0,
        1.0,
        dir_id,
        CHAR_TYPE_HANGUL,
    )
    parsed["slot_valid"] = torch.tensor([1.0, 1.0, 1.0 if jong else 0.0], dtype=torch.float32)
    return parsed


def build_tables(chars):
    raw_table = torch.zeros(len(chars) + 1, RAW_BITS, dtype=torch.float32)
    filt_tables = {
        "raw58_bits": torch.zeros(len(chars) + 1, RAW_BITS, dtype=torch.float32),
        "cho_bits": torch.zeros(len(chars) + 1, CHO_SLOT_BITS, dtype=torch.float32),
        "jung_bits": torch.zeros(len(chars) + 1, JUNG_SLOT_BITS, dtype=torch.float32),
        "jong_bits": torch.zeros(len(chars) + 1, JONG_SLOT_BITS, dtype=torch.float32),
        "cho_mask": torch.zeros(len(chars) + 1, CHO_SLOT_BITS, dtype=torch.float32),
        "jung_mask": torch.zeros(len(chars) + 1, JUNG_SLOT_BITS, dtype=torch.float32),
        "jong_mask": torch.zeros(len(chars) + 1, JONG_SLOT_BITS, dtype=torch.float32),
        "slot_valid": torch.zeros(len(chars) + 1, 3, dtype=torch.float32),
        "control": torch.zeros(len(chars) + 1, CONTROL_DIM, dtype=torch.float32),
    }

    for idx, ch in enumerate(chars, start=1):
        raw_table[idx] = raw58_tensor_for_char(ch)
        filt_tables["raw58_bits"][idx] = raw_table[idx]
        item = filter_item_for_char(ch)
        for key in filt_tables:
            if key == "raw58_bits":
                continue
            filt_tables[key][idx] = item[key]
    return raw_table, filt_tables


# ============================================================
# [SECTION 2] MODELS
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
        self.cm = nn.Sequential(nn.Linear(dim, dim * 4), nn.ReLU(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        x = x + self.tm(self.ln1(x))
        x = x + self.cm(self.ln2(x))
        return x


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
        denom = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        pooled = (x * mask.unsqueeze(-1)).sum(dim=2) / denom
        empty = (mask.sum(dim=-1, keepdim=True) == 0).float()
        pooled = pooled + empty * self.empty_state.view(1, 1, -1)
        return self.norm(pooled)


class GLIMEncoder2Filter(nn.Module):
    def __init__(self, hidden_dim=HIDDEN):
        super().__init__()
        self.cho_encoder = BitSlotEncoder(CHO_SLOT_BITS, hidden_dim)
        self.jung_encoder = BitSlotEncoder(JUNG_SLOT_BITS, hidden_dim)
        self.jong_encoder = BitSlotEncoder(JONG_SLOT_BITS, hidden_dim)
        self.control_proj = nn.Sequential(nn.Linear(CONTROL_DIM, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.slot_gate = nn.Sequential(nn.Linear(CONTROL_DIM, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3), nn.Sigmoid())
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 7 + 3, hidden_dim * 2), nn.SiLU(), nn.Linear(hidden_dim * 2, hidden_dim))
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
            [cho_g, jung_g, jong_g, cho_g * jung_g, jung_g * jong_g, cho_g * jong_g, control_state, batch["slot_valid"]],
            dim=-1,
        )
        return self.norm(self.fuse(fused))


class Raw58Encoder(nn.Module):
    def __init__(self, hidden_dim=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(RAW_BITS, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, batch):
        return self.net(batch["raw58_bits"])


class LateLex02RWKVLM(nn.Module):
    def __init__(self, vocab_size, hidden_dim=HIDDEN, num_layers=N_LAYERS):
        super().__init__()
        self.filter = GLIMEncoder2Filter(hidden_dim=hidden_dim)
        self.raw58 = Raw58Encoder(hidden_dim=hidden_dim)
        self.lex_mix = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.lex_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.lex_floor = 0.20
        self.scale_floor = 0.05
        self.scale_cap = 0.25
        self.raw_res_scale = nn.Parameter(torch.tensor(0.12))
        self.mix_res_scale = nn.Parameter(torch.tensor(0.12))
        nn.init.constant_(self.lex_gate[-1].bias, 1.5)
        self.late_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([RWKVBlock(hidden_dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, batch):
        filt = self.filter(batch)
        raw = self.raw58(batch)
        x = filt
        for block in self.blocks:
            x = block(x)
        ctx = self.norm(x)
        mix = self.lex_mix(torch.cat([ctx, raw], dim=-1))
        gate = self.lex_floor + (1.0 - self.lex_floor) * torch.sigmoid(self.lex_gate(torch.cat([ctx, raw], dim=-1)))
        raw_scale = torch.clamp(self.raw_res_scale, min=self.scale_floor, max=self.scale_cap)
        mix_scale = torch.clamp(self.mix_res_scale, min=self.scale_floor, max=self.scale_cap)
        late = self.late_norm(ctx + gate * (raw_scale * raw + mix_scale * mix))
        return self.head(late)


class FilterRWKVLM(nn.Module):
    def __init__(self, vocab_size, hidden_dim=HIDDEN, num_layers=N_LAYERS):
        super().__init__()
        self.filter = GLIMEncoder2Filter(hidden_dim=hidden_dim)
        self.blocks = nn.ModuleList([RWKVBlock(hidden_dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, batch):
        x = self.filter(batch)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x)


def sanitize_state_dict(state):
    return {k.replace("_orig_mod.", ""): v for k, v in state.items()}


def load_state(model, path):
    incoming = torch.load(path, map_location=DEVICE)
    if isinstance(incoming, dict) and "model_state" in incoming:
        state = sanitize_state_dict(incoming["model_state"])
    elif isinstance(incoming, dict) and "state_dict" in incoming:
        state = sanitize_state_dict(incoming["state_dict"])
    elif isinstance(incoming, dict) and "model" in incoming:
        state = sanitize_state_dict(incoming["model"])
    else:
        state = sanitize_state_dict(incoming)
    incompatible = model.load_state_dict(state, strict=False)
    missing = len(getattr(incompatible, "missing_keys", []))
    unexpected = len(getattr(incompatible, "unexpected_keys", []))
    print(f"[Load] {os.path.basename(path)} | missing={missing} | unexpected={unexpected}")


# ============================================================
# [SECTION 3] GENERATION
# ============================================================
def sample_next(logits):
    logits = logits / max(TEMPERATURE, 1e-5)
    if TOP_K > 0:
        topv, topi = torch.topk(logits, min(TOP_K, logits.size(-1)))
        probs = torch.softmax(topv, dim=-1)
        pick = torch.multinomial(probs, 1)
        return topi.gather(-1, pick).item()
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()


def build_raw_input(prompt, char2idx, raw_table):
    ids = [char2idx.get(ch, 0) for ch in prompt[-SEQ_LEN:]]
    T = len(ids)
    x = raw_table[torch.tensor(ids, dtype=torch.long, device=DEVICE)].unsqueeze(0)
    return x, T


def build_filter_input(prompt, char2idx, filt_tables):
    ids = [char2idx.get(ch, 0) for ch in prompt[-SEQ_LEN:]]
    idx = torch.tensor(ids, dtype=torch.long, device=DEVICE)
    batch = {k: v[idx].unsqueeze(0) for k, v in filt_tables.items()}
    return batch, len(ids)


@torch.inference_mode()
def generate_filter(model, prompt, chars, char2idx, filt_tables):
    out = prompt
    for _ in range(MAX_NEW_TOKENS):
        batch, T = build_filter_input(out, char2idx, filt_tables)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(USE_BF16 and DEVICE.type == "cuda")):
            logits = model(batch)
        next_id = sample_next(logits[0, T - 1])
        out += chars[next_id - 1] if next_id > 0 else " "
    return out


@torch.inference_mode()
def generate_hybrid(model, prompt, chars, char2idx, filt_tables):
    out = prompt
    for _ in range(MAX_NEW_TOKENS):
        batch, T = build_filter_input(out, char2idx, filt_tables)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(USE_BF16 and DEVICE.type == "cuda")):
            logits = model(batch)
        next_id = sample_next(logits[0, T - 1])
        out += chars[next_id - 1] if next_id > 0 else " "
    return out


def main():
    assert os.path.exists(CORPUS_PATH), f"Missing corpus file: {CORPUS_PATH}"

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        text = f.read(10_000_000)

    chars = sorted(set(text))
    char2idx = {c: i + 1 for i, c in enumerate(chars)}
    char2idx["<UNK>"] = 0
    raw_table, filt_tables = build_tables(chars)
    raw_table = raw_table.to(DEVICE)
    filt_tables = {k: v.to(DEVICE) for k, v in filt_tables.items()}

    print(f"[Cache] Vocab built: {len(char2idx)}")
    print(f"[Config] seq_len={SEQ_LEN} | hidden={HIDDEN} | layers={N_LAYERS} | temp={TEMPERATURE} | top_k={TOP_K}")

    filter_model = None
    if os.path.exists(FILTER_CKPT_PATH):
        filter_model = FilterRWKVLM(len(char2idx)).to(DEVICE)
        load_state(filter_model, FILTER_CKPT_PATH)
        filter_model.eval()
        print(f"[Checkpoint] Filter loaded: {FILTER_CKPT_PATH}")
    else:
        print(f"[WARN] Filter checkpoint missing: {FILTER_CKPT_PATH}")

    latelex02_model = None
    if os.path.exists(LATELEX02_CKPT_PATH):
        latelex02_model = LateLex02RWKVLM(len(char2idx)).to(DEVICE)
        load_state(latelex02_model, LATELEX02_CKPT_PATH)
        latelex02_model.eval()
        print(f"[Checkpoint] LateLex02 loaded: {LATELEX02_CKPT_PATH}")
    else:
        print(f"[WARN] LateLex02 checkpoint missing: {LATELEX02_CKPT_PATH}")

    if latelex02_model is None and filter_model is None:
        raise RuntimeError("No checkpoint available for generation.")

    print("\n[Compare Generation Starts]")
    for i, prompt in enumerate(PROMPTS, start=1):
        print("\n" + "=" * 80)
        print(f"[Prompt {i}] {prompt}")
        print("-" * 80)
        if filter_model is not None:
            print("[FILTER -> RWKV]")
            print(generate_filter(filter_model, prompt, chars, char2idx, filt_tables))
            print("-" * 80)
        if latelex02_model is not None:
            print("[LATELEX02 FILTER+RAW58 -> RWKV]")
            print(generate_hybrid(latelex02_model, prompt, chars, char2idx, filt_tables))


if __name__ == "__main__":
    main()
