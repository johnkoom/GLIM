"""
GLIM Encoder2 Filter Front-End
==============================

This file is the "filter-only" structural front-end for GLIM Encoder2.

Why it exists:
- Before combining GLIM Encoder2 structure with RWKV/context mixing,
  we first want to know whether a simple structural filter can already
  separate the key signals.
- This keeps the experiment clean:
  1. filter-only baseline
  2. filter -> RWKV experiment

What this file does:
- parse GLIM Encoder2 58-bit codes into structured planes
- build content/control tensors
- encode cho/jung/jong slots independently
- fuse them with a simple filter (no intra-syllable attention)
"""

import unicodedata
from typing import Dict, List

import torch
import torch.nn as nn

import glim_encoder2 as ge2


# ============================================================
# Control feature conventions
# ============================================================
PAD_CHAR = "\0"

DIR_NONE = 0
DIR_UP = 1
DIR_DOWN = 2
DIR_LEFT = 3
DIR_RIGHT = 4
NUM_DIR_CLASSES = 5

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


def dominant_direction_id(jung: str) -> int:
    if jung in {"ㅗ", "ㅘ", "ㅙ", "ㅚ", "ㅛ"}:
        return DIR_UP
    if jung in {"ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ"}:
        return DIR_DOWN
    if jung in {"ㅓ", "ㅔ", "ㅕ", "ㅖ"}:
        return DIR_LEFT
    if jung in {"ㅏ", "ㅐ", "ㅑ", "ㅒ"}:
        return DIR_RIGHT
    return DIR_NONE


def is_hangul_syllable(char: str) -> bool:
    return len(char) == 1 and 0xAC00 <= ord(char) <= 0xD7A3


def char_type_id(char: str) -> int:
    if char == PAD_CHAR:
        return CHAR_TYPE_PAD
    if is_hangul_syllable(char):
        return CHAR_TYPE_HANGUL
    if char.isspace():
        return CHAR_TYPE_SPACE
    if unicodedata.category(char).startswith("P"):
        return CHAR_TYPE_PUNCT
    return CHAR_TYPE_OTHER


def build_control_vector(
    cho_len: float,
    jung_len: float,
    jong_len: float,
    has_jong: float,
    is_compound_jong: float,
    is_hangul: float,
    dir_id: int,
    ctype_id: int,
) -> torch.Tensor:
    dir_onehot = torch.zeros(NUM_DIR_CLASSES, dtype=torch.float32)
    dir_onehot[dir_id] = 1.0

    char_type = torch.zeros(NUM_CHAR_TYPES, dtype=torch.float32)
    char_type[ctype_id] = 1.0

    base = torch.tensor(
        [
            cho_len,
            jung_len,
            jong_len,
            has_jong,
            is_compound_jong,
            is_hangul,
        ],
        dtype=torch.float32,
    )
    return torch.cat([base, dir_onehot, char_type], dim=0)


def bit_string_to_tensor(bit_string: str, slot_size: int) -> torch.Tensor:
    values = [1.0 if ch == "1" else 0.0 for ch in bit_string[:slot_size]]
    if len(values) < slot_size:
        values.extend([0.0] * (slot_size - len(values)))
    return torch.tensor(values, dtype=torch.float32)


def mask_from_length(length: int, slot_size: int) -> torch.Tensor:
    mask = torch.zeros(slot_size, dtype=torch.float32)
    if length > 0:
        mask[:length] = 1.0
    return mask


def parse_glim2_bits(bits: str) -> Dict[str, torch.Tensor]:
    if len(bits) != ge2.TOTAL_BITS:
        raise ValueError(f"expected {ge2.TOTAL_BITS} bits, got {len(bits)}")

    offset = 0

    cho_len = ge2.bits_to_int(bits[offset:offset + ge2.CHO_LEN_BITS])
    offset += ge2.CHO_LEN_BITS
    cho_slot = bits[offset:offset + ge2.CHO_SLOT_BITS]
    offset += ge2.CHO_SLOT_BITS

    jung_len = ge2.bits_to_int(bits[offset:offset + ge2.JUNG_LEN_BITS])
    offset += ge2.JUNG_LEN_BITS
    jung_slot = bits[offset:offset + ge2.JUNG_SLOT_BITS]
    offset += ge2.JUNG_SLOT_BITS

    jong_len = ge2.bits_to_int(bits[offset:offset + ge2.JONG_LEN_BITS])
    offset += ge2.JONG_LEN_BITS
    jong_slot = bits[offset:offset + ge2.JONG_SLOT_BITS]

    return {
        "cho_len": torch.tensor(float(cho_len), dtype=torch.float32),
        "jung_len": torch.tensor(float(jung_len), dtype=torch.float32),
        "jong_len": torch.tensor(float(jong_len), dtype=torch.float32),
        "cho_bits": bit_string_to_tensor(cho_slot, ge2.CHO_SLOT_BITS),
        "jung_bits": bit_string_to_tensor(jung_slot, ge2.JUNG_SLOT_BITS),
        "jong_bits": bit_string_to_tensor(jong_slot, ge2.JONG_SLOT_BITS),
        "cho_mask": mask_from_length(cho_len, ge2.CHO_SLOT_BITS),
        "jung_mask": mask_from_length(jung_len, ge2.JUNG_SLOT_BITS),
        "jong_mask": mask_from_length(jong_len, ge2.JONG_SLOT_BITS),
    }


def encode_char_to_planes(char: str) -> Dict[str, torch.Tensor]:
    if not is_hangul_syllable(char):
        return {
            "cho_bits": torch.zeros(ge2.CHO_SLOT_BITS, dtype=torch.float32),
            "jung_bits": torch.zeros(ge2.JUNG_SLOT_BITS, dtype=torch.float32),
            "jong_bits": torch.zeros(ge2.JONG_SLOT_BITS, dtype=torch.float32),
            "cho_mask": torch.zeros(ge2.CHO_SLOT_BITS, dtype=torch.float32),
            "jung_mask": torch.zeros(ge2.JUNG_SLOT_BITS, dtype=torch.float32),
            "jong_mask": torch.zeros(ge2.JONG_SLOT_BITS, dtype=torch.float32),
            "slot_valid": torch.zeros(3, dtype=torch.float32),
            "control": build_control_vector(
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                DIR_NONE,
                char_type_id(char),
            ),
        }

    bits = ge2.encode_syllable(char)
    parsed = parse_glim2_bits(bits)
    _, jung, jong = ge2.decompose_syllable(char)

    has_jong = 1.0 if jong else 0.0
    is_compound_jong = 1.0 if jong in ge2.COMPOUND_JONG_BITS else 0.0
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
            parsed["cho_len"].item() / ge2.CHO_SLOT_BITS,
            parsed["jung_len"].item() / ge2.JUNG_SLOT_BITS,
            parsed["jong_len"].item() / ge2.JONG_SLOT_BITS,
            has_jong,
            is_compound_jong,
            1.0,
            dir_id,
            CHAR_TYPE_HANGUL,
        ),
    }


def build_glim2_batch(texts: List[str], seq_len: int = None, device=None) -> Dict[str, torch.Tensor]:
    if not texts:
        raise ValueError("texts must not be empty")

    if seq_len is None:
        seq_len = max(len(t) for t in texts)

    B, T = len(texts), seq_len
    pad_item = encode_char_to_planes(PAD_CHAR)

    cho_bits = torch.zeros(B, T, ge2.CHO_SLOT_BITS, dtype=torch.float32)
    jung_bits = torch.zeros(B, T, ge2.JUNG_SLOT_BITS, dtype=torch.float32)
    jong_bits = torch.zeros(B, T, ge2.JONG_SLOT_BITS, dtype=torch.float32)
    cho_mask = torch.zeros(B, T, ge2.CHO_SLOT_BITS, dtype=torch.float32)
    jung_mask = torch.zeros(B, T, ge2.JUNG_SLOT_BITS, dtype=torch.float32)
    jong_mask = torch.zeros(B, T, ge2.JONG_SLOT_BITS, dtype=torch.float32)
    slot_valid = torch.zeros(B, T, 3, dtype=torch.float32)
    control = torch.zeros(B, T, CONTROL_DIM, dtype=torch.float32)
    token_mask = torch.zeros(B, T, dtype=torch.float32)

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

    for b, text in enumerate(texts):
        limit = min(len(text), seq_len)
        token_mask[b, :limit] = 1.0
        for t, ch in enumerate(text[:seq_len]):
            item = encode_char_to_planes(ch)
            cho_bits[b, t] = item["cho_bits"]
            jung_bits[b, t] = item["jung_bits"]
            jong_bits[b, t] = item["jong_bits"]
            cho_mask[b, t] = item["cho_mask"]
            jung_mask[b, t] = item["jung_mask"]
            jong_mask[b, t] = item["jong_mask"]
            slot_valid[b, t] = item["slot_valid"]
            control[b, t] = item["control"]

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
    }

    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}

    return batch


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    denom = mask.sum(dim=dim, keepdim=True).clamp_min(1.0)
    return (values * mask.unsqueeze(-1)).sum(dim=dim) / denom


class BitSlotEncoder(nn.Module):
    """Slot-local bit encoder with mask-aware pooling."""

    def __init__(self, slot_size: int, hidden_dim: int):
        super().__init__()
        self.slot_size = slot_size
        self.bit_proj = nn.Linear(2, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(slot_size, hidden_dim) * 0.02)
        self.norm = nn.LayerNorm(hidden_dim)
        self.empty_state = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, bits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.stack([bits, mask], dim=-1)
        x = self.bit_proj(x)
        x = x + self.pos_embed.view(1, 1, self.slot_size, -1)
        x = x * mask.unsqueeze(-1)

        pooled = masked_mean(x, mask, dim=2)
        empty = (mask.sum(dim=-1, keepdim=True) == 0).float()
        pooled = pooled + empty * self.empty_state.view(1, 1, -1)
        return self.norm(pooled)


class GLIMEncoder2Filter(nn.Module):
    """
    Filter-only structural front-end.

    No intra-syllable attention here.
    It just:
    - encodes cho/jung/jong slots separately
    - concatenates them with projected control signals
    - fuses them through a small MLP gate
    """

    def __init__(self, hidden_dim: int = 128, control_dim: int = CONTROL_DIM):
        super().__init__()
        self.cho_encoder = BitSlotEncoder(ge2.CHO_SLOT_BITS, hidden_dim)
        self.jung_encoder = BitSlotEncoder(ge2.JUNG_SLOT_BITS, hidden_dim)
        self.jong_encoder = BitSlotEncoder(ge2.JONG_SLOT_BITS, hidden_dim)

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

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cho_state = self.cho_encoder(batch["cho_bits"], batch["cho_mask"])
        jung_state = self.jung_encoder(batch["jung_bits"], batch["jung_mask"])
        jong_state = self.jong_encoder(batch["jong_bits"], batch["jong_mask"])
        control_state = self.control_proj(batch["control"])
        slot_gate = self.slot_gate(batch["control"]) * batch["slot_valid"]

        cho_g = cho_state * slot_gate[..., 0:1]
        jung_g = jung_state * slot_gate[..., 1:2]
        jong_g = jong_state * slot_gate[..., 2:3]

        cho_jung = cho_g * jung_g
        jung_jong = jung_g * jong_g
        cho_jong = cho_g * jong_g

        fused = torch.cat(
            [
                cho_g,
                jung_g,
                jong_g,
                cho_jung,
                jung_jong,
                cho_jong,
                control_state,
                batch["slot_valid"],
            ],
            dim=-1,
        )
        filtered_state = self.norm(self.fuse(fused))
        filtered_state = filtered_state * batch["token_mask"].unsqueeze(-1)

        return {
            "cho_state": cho_g,
            "jung_state": jung_g,
            "jong_state": jong_g,
            "control_state": control_state,
            "slot_gate": slot_gate,
            "filtered_state": filtered_state,
        }


def _smoke_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = ["\ubd04\ube44\uac00 \ub0b4\ub9ac\ub294 \uc800\ub141,", "\ub108 \uc5c6\ub294 \ubc29 \uc548\uc5d0\uc11c"]
    batch = build_glim2_batch(texts, seq_len=12, device=device)
    model = GLIMEncoder2Filter(hidden_dim=128).to(device)
    out = model(batch)

    print("=" * 72)
    print("GLIM Encoder2 Filter Smoke Test")
    print("=" * 72)
    print(f"device         : {device}")
    print(f"control_dim    : {CONTROL_DIM}")
    print(f"filtered shape : {tuple(out['filtered_state'].shape)}")
    print(f"cho shape      : {tuple(out['cho_state'].shape)}")
    print(f"jung shape     : {tuple(out['jung_state'].shape)}")
    print(f"jong shape     : {tuple(out['jong_state'].shape)}")
    print(f"token_mask sum : {batch['token_mask'].sum().item():.1f}")


if __name__ == "__main__":
    _smoke_test()
