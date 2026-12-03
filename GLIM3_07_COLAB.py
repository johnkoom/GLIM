# ============================================================
# GLIM3 07 - SAMPLE/GREEDY CLOSED-LOOP SOURCE DIAGNOSTIC
# ============================================================
#
# 목표:
#   GLIM3_05 체크포인트를 학습 없이 고정하고, 남은 구문 반복이
#   출력기 집중, 몸통 상태 붕괴, 출력-상태 폐루프 중 어디에서 시작하는지 가른다.
#
# 단일 질문:
#   같은 이진 상태를 GLIM frame register와 detached probe가 동시에 채점하고,
#   두 출력기가 각각 greedy/sample 경로를 운전할 때 반복 원인이 분리되는가?
#
# 고정:
#   - GLIM3_05의 입력 compiler, 6-bit 의미 상태, dyadic A/B 재귀,
#     frame-addressed register, detached probe, 모든 학습 파라미터.
#   - 체크포인트 이후 파라미터 갱신 0, backward 0, optimizer 0.
#
# 사전등록 분기:
#   OUTPUT_READOUT_CANDIDATE:
#     같은 상태에서 GLIM 출력기가 probe보다 일관되게 더 좁고,
#     probe가 경로를 운전하면 반복이 실질적으로 감소한다.
#   BODY_STATE_CANDIDATE:
#     출력기와 sampling을 바꿔도 반복이 남고 이진 상태 다양성도 낮다.
#   STATE_READOUT_FEEDBACK_CANDIDATE:
#     같은 상태의 두 출력기 집중도 차이는 작지만, 운전 출력기에 따라
#     다음 상태 궤적과 반복이 크게 갈린다.
#   INCONCLUSIVE:
#     위 인과 기준을 만족하지 않는다. 다음 처방을 자동 승인하지 않는다.
#
# Float latent parameters, STE gradients, and float tensor simulation are scaffolding.
# Actual packed XNOR/popcount remains zero until a packed kernel is implemented.
# ============================================================

import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from google.colab import drive

    drive.mount('/content/drive')
except Exception:
    print("google.colab unavailable; skipping Drive mount.")


# ============================================================
# Configuration
# ============================================================

CODE_VERSION = "GLIM3_07"
CORPUS_PATH = os.environ.get("GLIM_CORPUS_PATH", "/content/drive/MyDrive/korean_corpus.txt")
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_05_CHECKPOINT",
    "/content/drive/MyDrive/glim3_05_restored_frame_register.pt",
)
RESULTS_PATH = "/content/drive/MyDrive/glim3_07_closed_loop_source_results.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
AMP_DTYPE = torch.bfloat16 if USE_AMP and torch.cuda.is_bf16_supported() else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16
USE_COMPILE = False
USE_LAYER_CHECKPOINT = True

SEQ_LEN = 256
BATCH_SIZE = 512
EVAL_BATCH_SIZE = 64
TRAIN_STRIDE = 4
EPOCHS = 1
MAX_TRAIN_STEPS = 500
DATA_CHARS = 50_000_000
VOCAB_CHARS = 200_000_000
CORPUS_CHARS = 200_000_000

BINARY_DIM = 512
WORD_BITS = 6
WORD_FRAC_BITS = 3
IMPORTANCE_BITS = 3
TIME_HORIZONS = (4, 16, 64, 256)
HORIZON_ROTATION_STEPS = (1, 3, 5, 7)
MEMORY_DECAY_SHIFTS = (2, 4, 6, 8)
MEMORY_SCAN_CHUNK = 16
N_CONTEXT_LAYERS = 6
COMPOSER_EXPANSION = 4
PROBE_STRIDE = 8

# Legacy 05 definitions remain below for result-file compatibility, but 08 never
# instantiates them. The active model starts at GLIMBitWordLM.
SLOT_BANK_DIM = 96
CONSENSUS_THRESHOLDS = ((1, 2), (3, 4))
DENSITY_THRESHOLDS = ((1, 4),)
COUNTER_PLANES = 4
IDENTITY_ROTATIONS = (7, 29, 61, 127)

CORE_LR = 8e-4
PROBE_LR = 8e-4
WARMUP_STEPS = 500
LABEL_SMOOTHING = 0.10
MAX_GRAD_NORM = 1.0
LOG_EVERY = 100
MINI_VAL_EVERY = 250
MINI_VAL_WINDOWS = 256
FINAL_VAL_WINDOWS = 1024
GENERATION_STEPS = ()

SEED = 42
TRAIN_SEED = SEED + 1001
GEN_SEED = SEED + 2001
GEN_MAX_NEW_TOKENS = 100
GEN_TEMPERATURE = 0.85
GEN_TOP_K = 40
SAMPLE_SEEDS = (3041, 3042, 3043, 3044)
VERIFY_VAL_WINDOWS = 64

# 05의 육안 반복 수준을 넘는 변화를 "효과"로 부르기 위한 최소선.
MIN_REPEAT4_EFFECT = 0.08
MIN_EFFECTIVE_VOCAB_RATIO = 1.25
MIN_STATE_DIVERSITY_EFFECT = 0.10
HIGH_REPEAT4_LINE = 0.40
LOW_STATE_UNIQUE_LINE = 0.35

PROTOTYPE_UNIQUE_LINE = 1.0
SHORT_IDENTITY_CHANGE_LINE = 0.05
GLIM2_1K_BPC_REFERENCE = 3.9198
GLIM2_BINARY_PARAMETER_REFERENCE = 20_215_296
GLIM5_05_BPC_REFERENCE = 6.7231
GLIM5_07_500_BPC_REFERENCE = 6.2498
GLIM5_07_500_PROBE_BPC_REFERENCE = 4.7685
CONTEXT_GAIN_LINE = 0.25
SENTENCE_GATE_BPC = 4.60
GLIM2_DOMINANCE_BPC = GLIM2_1K_BPC_REFERENCE
FRAME_OUTPUT_BPC_LINE = 5.10
FRAME_OUTPUT_GAP_LINE = 0.35
FRAME_OUTPUT_PARTIAL_GAIN = 0.50
HISTORICAL_08_BPC = 4.5116
HISTORICAL_08_PROBE_BPC = 4.5672
HISTORICAL_08_CONTEXT_GAIN = 0.8209
REPRODUCTION_BPC_TOLERANCE = 0.10
REPEAT4_GATE = 0.40
SUFFIX_CYCLE_GATE = 0.45
CROSS_PROMPT_6GRAM_GATE = 0.20
UNIQUE_CHAR_GATE = 0.10

PROMPTS = (
    "봄비가 내리는 저녁",
    "오늘 아침에 일어나니",
    "한글은 세종대왕이 만든",
    "인공지능이란 컴퓨터가",
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def autocast_ctx():
    if USE_AMP:
        return torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE)
    return nullcontext()


def reset_rng(seed, label):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[SEED] {label}={seed}")


# ============================================================
# Deterministic reversible 58-bit GLIM frame
# ============================================================

CHOSUNG_LIST = ["ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
JUNGSUNG_LIST = ["ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ"]
JONGSUNG_LIST = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]

CONSONANT_BITS = {
    "ㄱ": "1011", "ㄲ": "10111011", "ㄴ": "1110", "ㄷ": "101110", "ㄸ": "101110101110",
    "ㄹ": "1011101110", "ㅁ": "11101110", "ㅂ": "11111010", "ㅃ": "1111101011111010",
    "ㅅ": "1111", "ㅆ": "11111111", "ㅇ": "0", "ㅈ": "101111", "ㅉ": "101111101111",
    "ㅊ": "11101111", "ㅋ": "101011", "ㅌ": "10111010", "ㅍ": "10111110", "ㅎ": "11100",
}

VOWEL_BITS = {
    "ㅏ": "1111", "ㅐ": "111111", "ㅑ": "11111111", "ㅒ": "1111111111",
    "ㅓ": "1110", "ㅔ": "111011", "ㅕ": "11101110", "ㅖ": "1110111011",
    "ㅗ": "1000", "ㅘ": "10001111", "ㅙ": "1000111111", "ㅚ": "100011",
    "ㅛ": "10001000", "ㅜ": "1001", "ㅝ": "10011110", "ㅞ": "1001111011",
    "ㅟ": "100111", "ㅠ": "10011001", "ㅡ": "10", "ㅢ": "1011", "ㅣ": "11",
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

CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
TOTAL_BITS = CHO_LEN_B + CHO_SLOT + JUNG_LEN_B + JUNG_SLOT + JONG_LEN_B + JONG_SLOT
NONHANGUL_CODEPOINT_BITS = 21
SLOT_SLICES = ((0, 5), (5, 21), (21, 25), (25, 35), (35, 40), (40, 58))
SLOT_NAMES = (
    "cho_length",
    "cho_payload",
    "jung_length",
    "jung_payload",
    "jong_length",
    "jong_payload",
)


def _int2b(value, width):
    return format(value, f"0{width}b")


def _pad(bits, width):
    return bits.ljust(width, "0")


def _get_con_bits(jamo):
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    return COMPOUND_JONG_BITS.get(jamo, "")


def encode_syllable_58bit(char):
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho_i = code // (21 * 28)
    jung_i = (code % (21 * 28)) // 28
    jong_i = code % 28
    cho = CHOSUNG_LIST[cho_i]
    jung = JUNGSUNG_LIST[jung_i]
    jong = JONGSUNG_LIST[jong_i]
    cb = CONSONANT_BITS[cho]
    jb = VOWEL_BITS[jung]
    jjb = _get_con_bits(jong) if jong else ""
    bits = (
        _int2b(len(cb), CHO_LEN_B) + _pad(cb, CHO_SLOT)
        + _int2b(len(jb), JUNG_LEN_B) + _pad(jb, JUNG_SLOT)
        + _int2b(len(jjb), JONG_LEN_B) + _pad(jjb, JONG_SLOT)
    )
    return [float(bit) for bit in bits]


def encode_nonhangul_58bit(char):
    codepoint = ord(char)
    if codepoint > 0x10FFFF:
        return None
    bits = (
        "0" * CHO_LEN_B
        + _int2b(codepoint, NONHANGUL_CODEPOINT_BITS)
        + "0" * (TOTAL_BITS - CHO_LEN_B - NONHANGUL_CODEPOINT_BITS)
    )
    return [float(bit) for bit in bits]


def build_glim_frame(char):
    if len(char) != 1:
        return [0.0] * TOTAL_BITS
    if "가" <= char <= "힣":
        return encode_syllable_58bit(char)
    return encode_nonhangul_58bit(char)


def build_frame_table(idx2char):
    table = torch.zeros(len(idx2char), TOTAL_BITS, dtype=torch.float32)
    for token_id in range(len(idx2char)):
        table[token_id] = torch.tensor(build_glim_frame(idx2char[token_id]))
    valid_frames = table[1:].to(torch.uint8)  # ID 0 is <UNK>, not an output frame.
    unique_rows = torch.unique(valid_frames, dim=0).size(0)
    if unique_rows != valid_frames.size(0):
        raise RuntimeError(
            f"raw GLIM frame collision: unique={unique_rows}, valid_vocab={valid_frames.size(0)}"
        )
    print(
        f"[GLIM-FRAME] shape={tuple(table.shape)} valid_vocab={valid_frames.size(0)} "
        "raw_unique=100.000% (<UNK> excluded)"
    )
    return table


# ============================================================
# Binary learning primitives
# ============================================================

class HardSignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * (x.abs() <= 1).to(grad_output.dtype)


def hard_sign(x):
    return HardSignSTE.apply(x)


class BinaryProjection(nn.Module):
    """Latent float weights, exact bipolar forward weights and outputs."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.uniform_(self.weight, -1 / math.sqrt(in_features), 1 / math.sqrt(in_features))

    def forward(self, x):
        weight_binary = hard_sign(self.weight)
        projected = F.linear(x, weight_binary) / math.sqrt(self.in_features)
        return hard_sign(projected)


class GLIMWholeFrameBinaryCode(nn.Module):
    """Injective six-bank code whose learned bits all see the complete frame."""

    def __init__(self, bank_dim=SLOT_BANK_DIM):
        super().__init__()
        self.bank_dim = bank_dim
        expansion_dim = bank_dim * len(SLOT_SLICES) - TOTAL_BITS
        self.whole_frame_expansion = BinaryProjection(TOTAL_BITS, expansion_dim)

    def encode_banks(self, frames01):
        bipolar = frames01.mul(2).sub(1)
        expansion = self.whole_frame_expansion(bipolar)
        banks = []
        expansion_offset = 0
        for start, end in SLOT_SLICES:
            raw_slot = bipolar[..., start:end]
            expansion_width = self.bank_dim - (end - start)
            slot_expansion = expansion[
                ..., expansion_offset : expansion_offset + expansion_width
            ]
            expansion_offset += expansion_width
            banks.append(torch.cat((raw_slot, slot_expansion), dim=-1))
        return torch.stack(banks, dim=-2)

    def forward(self, frames01):
        return self.encode_banks(frames01).flatten(start_dim=-2)


def _causal_window_sum(sequence, horizon):
    work = sequence.float()
    prefix = torch.cat(
        (torch.zeros_like(work[:, :1]), torch.cumsum(work, dim=1)), dim=1
    )
    end = prefix[:, 1:]
    start_indices = (
        torch.arange(1, sequence.size(1) + 1, device=sequence.device) - horizon
    ).clamp_min(0)
    start = prefix.index_select(1, start_indices)
    return end - start


def _rotate_sequence_by_time(sequence, rotation_step, inverse=False):
    time = torch.arange(sequence.size(1), device=sequence.device).view(-1, 1)
    channels = torch.arange(sequence.size(2), device=sequence.device).view(1, -1)
    shifts = (time * rotation_step) % sequence.size(2)
    indices = channels + shifts if inverse else channels - shifts
    indices = indices.remainder(sequence.size(2)).view(1, sequence.size(1), -1)
    return sequence.gather(-1, indices.expand(sequence.size(0), -1, -1))


def _sequence_window_lengths(sequence_length, horizon, device, context_mode):
    if context_mode == "last_only":
        return torch.ones(1, sequence_length, 1, device=device)
    lengths = torch.arange(1, sequence_length + 1, device=device).clamp_max(horizon)
    return lengths.view(1, sequence_length, 1).float()


def _fraction_comparison_plane(observed, total, threshold, tie_bits, require_total):
    numerator, denominator = threshold
    margin = observed.float() * denominator - total.float() * numerator
    plane = hard_sign(margin + tie_bits.float() * 0.5)
    if require_total:
        plane = torch.where(total > 0, plane, -torch.ones_like(plane))
    return plane


def _normalized_counter_planes(
    signed_votes,
    write_counts,
    tie_bits,
    effective_horizon,
):
    sign_plane = hard_sign(signed_votes.float() + tie_bits.float() * 0.5)
    agreement = signed_votes.float().abs()
    planes = [sign_plane]
    planes.extend(
        _fraction_comparison_plane(
            agreement,
            write_counts,
            threshold,
            tie_bits,
            require_total=True,
        )
        for threshold in CONSENSUS_THRESHOLDS
    )
    planes.extend(
        _fraction_comparison_plane(
            write_counts,
            effective_horizon,
            threshold,
            tie_bits,
            require_total=False,
        )
        for threshold in DENSITY_THRESHOLDS
    )
    return torch.cat(planes, dim=-1)


def _evidence_diagnostics(signed_votes, write_counts, effective_horizon):
    votes = signed_votes.detach().float()
    writes = write_counts.detach().float()
    active = writes > 0
    consensus = torch.where(active, votes.abs() / writes.clamp_min(1), 0.0)
    consensus = consensus.sum() / active.sum().clamp_min(1)
    density = (writes / effective_horizon.detach().float()).mean()
    return consensus, density


class GLIMBinaryTimeAccumulatorLayer(nn.Module):
    """Ordered binary evidence summarized by numerator/count comparisons."""

    def __init__(self, dim, identity_rotation):
        super().__init__()
        if dim % len(TIME_HORIZONS) != 0:
            raise ValueError("binary dim must divide evenly across time horizons")
        self.dim = dim
        self.identity_rotation = identity_rotation
        self.horizon_dim = dim // len(TIME_HORIZONS)
        self.max_horizon = max(TIME_HORIZONS)
        self.write_projection = BinaryProjection(dim, dim)
        self.value_projection = BinaryProjection(dim, dim)
        self.bitplane_projection = BinaryProjection(COUNTER_PLANES * dim, dim)
        self.read_projection = BinaryProjection(dim, dim)
        self.delta_projection = BinaryProjection(dim, dim)
        self.tie_bits = nn.Parameter(torch.empty(dim))
        nn.init.uniform_(self.tie_bits, -0.1, 0.1)

    def _memory_from_sequence(self, current, context_mode, return_diagnostics):
        write_pm = self.write_projection(current)
        write_gate = (write_pm + 1) * 0.5
        value = self.value_projection(current)
        signed_updates = write_gate * value
        tie_bits = hard_sign(self.tie_bits)
        counter_planes = []
        consensus_diagnostics = [] if return_diagnostics else None
        density_diagnostics = [] if return_diagnostics else None
        for horizon_index, horizon in enumerate(TIME_HORIZONS):
            start = horizon_index * self.horizon_dim
            end = start + self.horizon_dim
            updates = signed_updates[..., start:end]
            gates = write_gate[..., start:end]
            rotation_step = HORIZON_ROTATION_STEPS[horizon_index]
            phased_updates = _rotate_sequence_by_time(updates, rotation_step)
            phased_gates = _rotate_sequence_by_time(gates, rotation_step)
            if context_mode == "last_only":
                votes = phased_updates.float()
                writes = phased_gates.float()
            elif context_mode == "full":
                votes = _causal_window_sum(phased_updates, horizon)
                writes = _causal_window_sum(phased_gates, horizon)
            else:
                raise ValueError(f"unknown context mode: {context_mode}")
            relative_votes = _rotate_sequence_by_time(
                votes, rotation_step, inverse=True
            )
            relative_writes = _rotate_sequence_by_time(
                writes, rotation_step, inverse=True
            )
            effective_horizon = _sequence_window_lengths(
                current.size(1), horizon, current.device, context_mode
            )
            tie = tie_bits[start:end].view(1, 1, -1)
            counter_planes.append(
                _normalized_counter_planes(
                    relative_votes,
                    relative_writes,
                    tie,
                    effective_horizon,
                )
            )
            if return_diagnostics:
                consensus, density = _evidence_diagnostics(
                    relative_votes,
                    relative_writes,
                    effective_horizon,
                )
                consensus_diagnostics.append(consensus)
                density_diagnostics.append(density)
        all_planes = torch.cat(counter_planes, dim=-1).to(current.dtype)
        memory = self.bitplane_projection(all_planes)
        evidence_stats = None
        if return_diagnostics:
            evidence_stats = {
                "evidence_consensus": torch.stack(consensus_diagnostics).mean(),
                "evidence_density": torch.stack(density_diagnostics).mean(),
            }
        return memory, signed_updates, evidence_stats

    def _apply_context(self, current, identity, memory):
        read_pm = self.read_projection(current * memory)
        read_gate = (read_pm + 1) * 0.5
        selected_context = read_gate * memory + (1 - read_gate) * current
        rotated_identity = torch.roll(identity, self.identity_rotation, dims=-1)
        interaction = current * selected_context * rotated_identity
        delta = self.delta_projection(interaction)
        flip_factor = 1 + read_gate * (delta - 1)
        return current * flip_factor, read_gate, flip_factor

    def forward(
        self,
        current,
        identity,
        context_mode="full",
        return_diagnostics=False,
    ):
        memory, signed_updates, evidence_stats = self._memory_from_sequence(
            current, context_mode, return_diagnostics
        )
        updated, read_gate, flip_factor = self._apply_context(
            current, identity, memory
        )
        if return_diagnostics:
            diagnostics = {
                "write_rate": (signed_updates.detach() != 0).float().mean(),
                "memory_positive_rate": (memory.detach() > 0).float().mean(),
                "read_rate": read_gate.detach().mean(),
                "flip_rate": (flip_factor.detach() < 0).float().mean(),
                **evidence_stats,
            }
            return updated, diagnostics
        return updated

    def step(self, current, identity, cache=None, return_diagnostics=False):
        write_pm = self.write_projection(current)
        write_gate = (write_pm + 1) * 0.5
        value = self.value_projection(current)
        signed_update = write_gate * value
        if cache is None:
            update_queue = torch.zeros(
                current.size(0),
                self.max_horizon,
                self.dim,
                device=current.device,
                dtype=current.dtype,
            )
            write_queue = torch.zeros_like(update_queue)
            running_votes = torch.zeros_like(current, dtype=torch.float32)
            running_writes = torch.zeros_like(current, dtype=torch.float32)
            position = 0
        else:
            update_queue, write_queue, running_votes, running_writes, position = cache

        next_votes = running_votes.clone()
        next_writes = running_writes.clone()
        phased_update = torch.empty_like(signed_update)
        phased_write = torch.empty_like(write_gate)
        counter_planes = []
        consensus_diagnostics = [] if return_diagnostics else None
        density_diagnostics = [] if return_diagnostics else None
        tie_bits = hard_sign(self.tie_bits)
        for horizon_index, horizon in enumerate(TIME_HORIZONS):
            start = horizon_index * self.horizon_dim
            end = start + self.horizon_dim
            rotation_step = HORIZON_ROTATION_STEPS[horizon_index]
            phase_shift = (position * rotation_step) % self.horizon_dim
            update_slice = torch.roll(
                signed_update[:, start:end], shifts=phase_shift, dims=-1
            )
            write_slice = torch.roll(
                write_gate[:, start:end], shifts=phase_shift, dims=-1
            )
            phased_update[:, start:end] = update_slice
            phased_write[:, start:end] = write_slice
            outgoing = update_queue[:, -horizon, start:end].float()
            outgoing_write = write_queue[:, -horizon, start:end].float()
            votes = (
                running_votes[:, start:end]
                + update_slice.float()
                - outgoing
            )
            writes = (
                running_writes[:, start:end]
                + write_slice.float()
                - outgoing_write
            )
            next_votes[:, start:end] = votes
            next_writes[:, start:end] = writes
            relative_votes = torch.roll(
                votes, shifts=-phase_shift, dims=-1
            )
            relative_writes = torch.roll(
                writes, shifts=-phase_shift, dims=-1
            )
            effective_horizon = torch.full_like(
                relative_writes,
                float(min(position + 1, horizon)),
            )
            tie = tie_bits[start:end].view(1, -1)
            counter_planes.append(
                _normalized_counter_planes(
                    relative_votes,
                    relative_writes,
                    tie,
                    effective_horizon,
                )
            )
            if return_diagnostics:
                consensus, density = _evidence_diagnostics(
                    relative_votes,
                    relative_writes,
                    effective_horizon,
                )
                consensus_diagnostics.append(consensus)
                density_diagnostics.append(density)
        all_planes = torch.cat(counter_planes, dim=-1).to(current.dtype)
        memory = self.bitplane_projection(all_planes)
        updated, read_gate, flip_factor = self._apply_context(
            current, identity, memory
        )
        next_queue = torch.cat(
            (update_queue[:, 1:], phased_update[:, None]), dim=1
        )
        next_write_queue = torch.cat(
            (write_queue[:, 1:], phased_write[:, None]), dim=1
        )
        diagnostics = None
        if return_diagnostics:
            diagnostics = {
                "write_rate": (signed_update.detach() != 0).float().mean(),
                "memory_positive_rate": (memory.detach() > 0).float().mean(),
                "read_rate": read_gate.detach().mean(),
                "flip_rate": (flip_factor.detach() < 0).float().mean(),
                "evidence_consensus": torch.stack(consensus_diagnostics).mean(),
                "evidence_density": torch.stack(density_diagnostics).mean(),
            }
        next_cache = (
            next_queue,
            next_write_queue,
            next_votes,
            next_writes,
            position + 1,
        )
        return updated, next_cache, diagnostics


class GLIMNativeBinaryLM(nn.Module):
    def __init__(self, frame_table, dim=BINARY_DIM, n_layers=N_CONTEXT_LAYERS):
        super().__init__()
        if n_layers > len(IDENTITY_ROTATIONS):
            raise ValueError("not enough pre-registered identity rotations")
        if dim % len(SLOT_SLICES) != 0:
            raise ValueError("binary dim must divide evenly into six slot banks")
        self.dim = dim
        self.bank_dim = dim // len(SLOT_SLICES)
        if self.bank_dim < max(end - start for start, end in SLOT_SLICES):
            raise ValueError("slot bank is too small to preserve its raw bits")
        self.n_layers = n_layers
        self.register_buffer("frame_table", frame_table)
        output_mask = torch.zeros(frame_table.size(0), dtype=torch.float32)
        output_mask[0] = -1e4
        self.register_buffer("output_mask", output_mask)
        self.slot_code = GLIMWholeFrameBinaryCode(self.bank_dim)
        self.context_layers = nn.ModuleList(
            GLIMBinaryTimeAccumulatorLayer(dim, IDENTITY_ROTATIONS[layer_index])
            for layer_index in range(n_layers)
        )

    def encode_ids(self, token_ids):
        return self.slot_code(self.frame_table[token_ids])

    def prototypes(self):
        return self.slot_code(self.frame_table)

    def score_states(self, states, prototypes=None):
        if prototypes is None:
            prototypes = self.prototypes()
        state_banks = states.unflatten(-1, (len(SLOT_SLICES), self.bank_dim))
        prototype_banks = prototypes.unflatten(-1, (len(SLOT_SLICES), self.bank_dim))
        logits = None
        for slot_index in range(len(SLOT_SLICES)):
            slot_logits = torch.matmul(
                state_banks[..., slot_index, :],
                prototype_banks[:, slot_index, :].transpose(0, 1),
            ) / math.sqrt(self.bank_dim)
            logits = slot_logits if logits is None else logits + slot_logits
        logits = logits / math.sqrt(len(SLOT_SLICES))
        return logits + self.output_mask.to(logits.dtype)

    def forward(
        self,
        token_ids,
        return_states=False,
        return_diagnostics=False,
        context_mode="full",
    ):
        identity = self.encode_ids(token_ids)
        states = identity
        diagnostics = []
        for layer in self.context_layers:
            if return_diagnostics:
                states, layer_diagnostics = layer(
                    states,
                    identity,
                    context_mode=context_mode,
                    return_diagnostics=True,
                )
                diagnostics.append(layer_diagnostics)
            elif self.training and USE_LAYER_CHECKPOINT and states.requires_grad:
                states = checkpoint(
                    lambda state, local_identity, active_layer=layer: active_layer(
                        state, local_identity, context_mode=context_mode
                    ),
                    states,
                    identity,
                    use_reentrant=False,
                )
            else:
                states = layer(states, identity, context_mode=context_mode)
        logits = self.score_states(states)
        if return_diagnostics:
            return logits, states, diagnostics
        if return_states:
            return logits, states
        return logits

    def step_token(self, token_ids, recurrent_states=None):
        identity = self.encode_ids(token_ids)
        if identity.ndim == 3:
            if identity.size(1) != 1:
                raise ValueError("step_token accepts one token per batch")
            identity = identity[:, 0]
        state = identity
        if recurrent_states is None:
            recurrent_states = [None] * self.n_layers
        next_recurrent = []
        for layer, cache in zip(self.context_layers, recurrent_states):
            state, next_cache, _ = layer.step(state, identity, cache)
            next_recurrent.append(next_cache)
        logits = self.score_states(state)
        return logits, next_recurrent, state


class FixedWordSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bits, frac_bits):
        scale = float(1 << frac_bits)
        qmin = -(1 << (bits - 1))
        qmax = (1 << (bits - 1)) - 1
        ctx.save_for_backward(x)
        ctx.bounds = (qmin / scale, qmax / scale)
        return torch.clamp(torch.round(x * scale), qmin, qmax) / scale

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        low, high = ctx.bounds
        return grad_output * ((x >= low) & (x <= high)), None, None


def fixed_word(x):
    """Six-bit signed word. Forward values are exact multiples of 2^-3."""
    return FixedWordSTE.apply(x, WORD_BITS, WORD_FRAC_BITS)


class UnitLevelsSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bits):
        levels = float((1 << bits) - 1)
        ctx.save_for_backward(x)
        ctx.levels = levels
        return torch.round(torch.clamp(x, 0, 1) * levels)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * ctx.levels * ((x >= 0) & (x <= 1)), None


def importance_word(x):
    """Three-bit unsigned integer importance word in the exact range 0..7."""
    return UnitLevelsSTE.apply((x + 4.0) / 8.0, IMPORTANCE_BITS)


def power_of_two_divisor(in_features):
    """Nearest upper power-of-two to sqrt(n), implementable as a right shift."""
    exponent = math.ceil(0.5 * math.log2(max(1, in_features)))
    return float(1 << exponent)


class BitSliceLinear(nn.Module):
    """One-bit weights times six-bit words, accumulated by bitplane popcounts."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.divisor = power_of_two_divisor(in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.uniform_(self.weight, -1 / math.sqrt(in_features), 1 / math.sqrt(in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        word = fixed_word(x)
        weight_binary = hard_sign(self.weight)
        bias = fixed_word(self.bias) if self.bias is not None else None
        return fixed_word(F.linear(word, weight_binary, bias) / self.divisor)


class GLIMFrameWordEncoder(nn.Module):
    """Full-frame binary lift with a deterministic raw-frame identity path."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.lift = BitSliceLinear(TOTAL_BITS, dim)

    def forward(self, frames01):
        bipolar = frames01.mul(2).sub(1)
        repeats = math.ceil(self.dim / TOTAL_BITS)
        raw_identity = bipolar.repeat_interleave(repeats, dim=-1)[..., : self.dim]
        return fixed_word(self.lift(bipolar) + raw_identity * 0.5)


class GLIMFrameOutputCompiler(nn.Module):
    """Untied structural compiler: valid 58-bit frame -> learned output word."""

    def __init__(self, dim):
        super().__init__()
        self.lift = BitSliceLinear(TOTAL_BITS, dim)
        self.compose = BitSliceLinear(dim, dim)
        self.bias = BitSliceLinear(dim, 1)

    def forward(self, frames01):
        bipolar = frames01.mul(2).sub(1)
        first = self.lift(bipolar)
        word = fixed_word(first + 0.5 * self.compose(first))
        return word, self.bias(word).squeeze(-1)


class GLIMFrameAssociativeRegister(nn.Module):
    """Exact GLIM-frame addresses with learned binary lexical values."""

    def __init__(self, frame_table, dim):
        super().__init__()
        self.dim = dim
        self.register_buffer("frame_addresses", frame_table.detach().clone())
        self.structural_compiler = GLIMFrameOutputCompiler(dim)
        self.semantic_xor_mask = nn.Parameter(
            torch.empty(frame_table.size(0), dim)
        )
        self.row_gain = nn.Parameter(torch.zeros(frame_table.size(0), 1))
        self.frame_bias = nn.Parameter(torch.zeros(frame_table.size(0)))
        nn.init.uniform_(
            self.semantic_xor_mask,
            -1 / math.sqrt(dim),
            1 / math.sqrt(dim),
        )

    def forward(self):
        structural_word, structural_bias = self.structural_compiler(
            self.frame_addresses
        )
        structural_sign = hard_sign(structural_word)
        lexical_word = structural_sign * hard_sign(self.semantic_xor_mask)
        gain = importance_word(self.row_gain) / ((1 << IMPORTANCE_BITS) - 1)
        output_word = fixed_word(0.5 * structural_word + gain * lexical_word)
        output_bias = fixed_word(structural_bias + self.frame_bias)
        return output_word, output_bias

    def frame_for_rows(self, row_ids):
        return self.frame_addresses[row_ids]


def _dyadic_decay_scan(updates, decay, chunk_size=MEMORY_SCAN_CHUNK):
    """Parallel training scan for state <- decay * state + update."""
    batch, length, dim = updates.shape
    state = torch.zeros(batch, dim, device=updates.device, dtype=torch.float32)
    outputs = torch.empty_like(updates, dtype=torch.float32)
    decay = decay.float().view(1, 1, dim)

    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        local = updates[:, start:end].float()
        local_length = end - start
        steps = torch.arange(local_length, device=updates.device, dtype=torch.float32)

        delta = steps.view(1, local_length) - steps.view(local_length, 1)
        valid = (delta >= 0).unsqueeze(-1)
        kernel = torch.pow(decay, delta.clamp_min(0).view(local_length, local_length, 1))
        kernel = torch.where(valid, kernel, torch.zeros_like(kernel))
        local_sum = torch.einsum("bid,ijd->bjd", local, kernel)
        state_scale = torch.pow(decay, (steps + 1).view(1, local_length, 1))
        chunk_output = state.unsqueeze(1) * state_scale + local_sum
        outputs[:, start:end] = chunk_output
        state = chunk_output[:, -1]
    return outputs


class GLIMBitMeasureLayer(nn.Module):
    """Ordered A/B integer memory plus saturating multi-bit residual composition."""

    def __init__(self, dim):
        super().__init__()
        if dim % len(TIME_HORIZONS) != 0:
            raise ValueError("word dimension must divide across time horizons")
        self.dim = dim
        self.horizon_dim = dim // len(TIME_HORIZONS)
        decay = []
        for shift in MEMORY_DECAY_SHIFTS:
            decay.extend([1.0 - 2.0 ** (-shift)] * self.horizon_dim)
        self.register_buffer("memory_decay", torch.tensor(decay, dtype=torch.float32))
        self.write_projection = BitSliceLinear(dim, dim)
        self.value_projection = BitSliceLinear(dim, dim)
        self.read_projection = BitSliceLinear(dim, dim)
        self.delta_projection = BitSliceLinear(dim, dim)
        self.compose_up = BitSliceLinear(dim, COMPOSER_EXPANSION * dim)
        self.compose_down = BitSliceLinear(COMPOSER_EXPANSION * dim, dim)

    def _memory_from_sequence(self, current, context_mode, return_diagnostics):
        write_mass = importance_word(self.write_projection(current))
        values = self.value_projection(current)
        # Six-bit value times three-bit mass is a nine-bit exact product. Do not
        # saturate it back to six bits before the A accumulator.
        weighted_values = values * write_mass
        phased_values = torch.empty_like(weighted_values)
        phased_mass = torch.empty_like(write_mass)
        for index, _ in enumerate(TIME_HORIZONS):
            start = index * self.horizon_dim
            end = start + self.horizon_dim
            rotation = HORIZON_ROTATION_STEPS[index]
            phased_values[..., start:end] = _rotate_sequence_by_time(
                weighted_values[..., start:end], rotation
            )
            phased_mass[..., start:end] = _rotate_sequence_by_time(
                write_mass[..., start:end], rotation
            )

        if context_mode == "last_only":
            numerators = phased_values.float()
            denominators = phased_mass.float()
        elif context_mode == "full":
            combined_updates = torch.cat((phased_values, phased_mass), dim=-1)
            combined_decay = torch.cat((self.memory_decay, self.memory_decay))
            combined_state = _dyadic_decay_scan(
                combined_updates, combined_decay
            )
            numerators, denominators = combined_state.split(self.dim, dim=-1)
        else:
            raise ValueError(f"unknown context mode: {context_mode}")

        memories = []
        consensus_values = [] if return_diagnostics else None

        for index, _ in enumerate(TIME_HORIZONS):
            start = index * self.horizon_dim
            end = start + self.horizon_dim
            rotation = HORIZON_ROTATION_STEPS[index]
            numerator = numerators[..., start:end]
            denominator = denominators[..., start:end]
            normalized = numerator / denominator.clamp_min(1)
            normalized = fixed_word(normalized)
            memories.append(
                _rotate_sequence_by_time(normalized, rotation, inverse=True)
            )
            if return_diagnostics:
                active = denominator > 0
                ratio = torch.where(
                    active,
                    numerator.abs() / denominator.clamp_min(1e-6),
                    torch.zeros_like(numerator),
                )
                consensus_values.append(ratio.mean())

        memory = torch.cat(memories, dim=-1).to(current.dtype)
        stats = None
        if return_diagnostics:
            stats = {
                "evidence_consensus": torch.stack(consensus_values).mean(),
                "evidence_density": (
                    write_mass.detach().float().mean() / ((1 << IMPORTANCE_BITS) - 1)
                ),
            }
        return memory, write_mass, stats

    def _apply_context(self, current, memory):
        read_mass = importance_word(
            self.read_projection(fixed_word(current * memory))
        )
        read_gate = read_mass / ((1 << IMPORTANCE_BITS) - 1)
        selected = fixed_word(read_gate * memory + (1 - read_gate) * current)
        delta = self.delta_projection(selected)
        state = fixed_word(current + 0.5 * delta)

        expanded = self.compose_up(state)
        compose_gate = importance_word(expanded)
        compose_gate = compose_gate / ((1 << IMPORTANCE_BITS) - 1)
        composed = self.compose_down(fixed_word(expanded * compose_gate))
        updated = fixed_word(state + 0.5 * composed)
        return updated, read_gate

    def forward(
        self,
        current,
        identity=None,
        context_mode="full",
        return_diagnostics=False,
    ):
        del identity
        memory, write_mass, stats = self._memory_from_sequence(
            current, context_mode, return_diagnostics
        )
        updated, read_mass = self._apply_context(current, memory)
        if not return_diagnostics:
            return updated
        diagnostics = {
            "write_rate": (
                write_mass.detach().float().mean() / ((1 << IMPORTANCE_BITS) - 1)
            ),
            "read_rate": read_mass.detach().float().mean(),
            "bit_flip_rate": (
                (updated.detach() >= 0) != (current.detach() >= 0)
            ).float().mean(),
            "flip_rate": (
                (updated.detach() >= 0) != (current.detach() >= 0)
            ).float().mean(),
            "memory_positive_rate": (memory.detach() > 0).float().mean(),
            **stats,
        }
        return updated, diagnostics

    def step(self, current, identity=None, cache=None, return_diagnostics=False):
        del identity
        write_mass = importance_word(self.write_projection(current))
        values = self.value_projection(current)
        weighted = values * write_mass
        if cache is None:
            running_a = torch.zeros_like(current, dtype=torch.float32)
            running_b = torch.zeros_like(current, dtype=torch.float32)
            position = 0
        else:
            running_a, running_b, position = cache

        next_a = running_a.clone()
        next_b = running_b.clone()
        memories = []
        consensus_values = [] if return_diagnostics else None

        for index, _ in enumerate(TIME_HORIZONS):
            start = index * self.horizon_dim
            end = start + self.horizon_dim
            rotation = HORIZON_ROTATION_STEPS[index]
            shift = (position * rotation) % self.horizon_dim
            value_slice = torch.roll(weighted[:, start:end], shifts=shift, dims=-1)
            mass_slice = torch.roll(write_mass[:, start:end], shifts=shift, dims=-1)
            decay = self.memory_decay[start:end].view(1, -1)
            numerator = decay * running_a[:, start:end] + value_slice.float()
            denominator = decay * running_b[:, start:end] + mass_slice.float()
            next_a[:, start:end] = numerator
            next_b[:, start:end] = denominator
            normalized = fixed_word(
                numerator / denominator.clamp_min(1)
            )
            memories.append(torch.roll(normalized, shifts=-shift, dims=-1))
            if return_diagnostics:
                consensus_values.append(
                    torch.where(
                        denominator > 0,
                        numerator.abs() / denominator.clamp_min(1e-6),
                        torch.zeros_like(numerator),
                    ).mean()
                )

        memory = torch.cat(memories, dim=-1).to(current.dtype)
        updated, read_mass = self._apply_context(current, memory)
        next_cache = (
            next_a,
            next_b,
            position + 1,
        )
        diagnostics = None
        if return_diagnostics:
            diagnostics = {
                "write_rate": (
                    write_mass.detach().float().mean() / ((1 << IMPORTANCE_BITS) - 1)
                ),
                "read_rate": read_mass.detach().float().mean(),
                "bit_flip_rate": (
                    (updated.detach() >= 0) != (current.detach() >= 0)
                ).float().mean(),
                "flip_rate": (
                    (updated.detach() >= 0) != (current.detach() >= 0)
                ).float().mean(),
                "memory_positive_rate": (memory.detach() > 0).float().mean(),
                "evidence_consensus": torch.stack(consensus_values).mean(),
                "evidence_density": (
                    write_mass.detach().float().mean() / ((1 << IMPORTANCE_BITS) - 1)
                ),
            }
        return updated, next_cache, diagnostics


class GLIMBitWordLM(nn.Module):
    def __init__(self, frame_table, dim=BINARY_DIM, n_layers=N_CONTEXT_LAYERS):
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        self.register_buffer("frame_table", frame_table)
        output_mask = torch.zeros(frame_table.size(0), dtype=torch.float32)
        output_mask[0] = -1e4
        self.register_buffer("output_mask", output_mask)
        self.input_compiler = GLIMFrameWordEncoder(dim)
        self.output_register = GLIMFrameAssociativeRegister(frame_table, dim)
        self.context_layers = nn.ModuleList(
            GLIMBitMeasureLayer(dim) for _ in range(n_layers)
        )

    def encode_ids(self, token_ids):
        # Dataset adapter only. The semantic core itself accepts frames directly.
        return self.encode_frames(self.frame_table[token_ids])

    def encode_frames(self, frames01):
        return self.input_compiler(frames01)

    def prototypes(self):
        words, _ = self.output_register()
        return words

    def score_states(self, states, prototypes=None):
        if prototypes is None:
            prototypes, frame_bias = self.output_register()
        else:
            _, frame_bias = self.output_register()
        logits = torch.matmul(states, prototypes.transpose(0, 1))
        logits = logits / power_of_two_divisor(self.dim)
        return logits + frame_bias + self.output_mask.to(logits.dtype)

    def _forward_words(
        self,
        identity,
        return_states=False,
        return_diagnostics=False,
        context_mode="full",
    ):
        states = identity
        diagnostics = []
        for layer in self.context_layers:
            if return_diagnostics:
                states, layer_diagnostics = layer(
                    states,
                    context_mode=context_mode,
                    return_diagnostics=True,
                )
                diagnostics.append(layer_diagnostics)
            elif self.training and USE_LAYER_CHECKPOINT and states.requires_grad:
                states = checkpoint(
                    lambda state, active_layer=layer: active_layer(
                        state, context_mode=context_mode
                    ),
                    states,
                    use_reentrant=False,
                )
            else:
                states = layer(states, context_mode=context_mode)
        logits = self.score_states(states)
        if return_diagnostics:
            return logits, states, diagnostics
        if return_states:
            return logits, states
        return logits

    def forward_frames(
        self,
        frames01,
        return_states=False,
        return_diagnostics=False,
        context_mode="full",
    ):
        return self._forward_words(
            self.encode_frames(frames01),
            return_states=return_states,
            return_diagnostics=return_diagnostics,
            context_mode=context_mode,
        )

    def forward(
        self,
        token_ids,
        return_states=False,
        return_diagnostics=False,
        context_mode="full",
    ):
        return self.forward_frames(
            self.frame_table[token_ids],
            return_states=return_states,
            return_diagnostics=return_diagnostics,
            context_mode=context_mode,
        )

    def logits_to_frames(self, logits):
        """Select the next valid GLIM frame; Unicode decoding stays outside core."""
        return self.output_register.frame_for_rows(logits.argmax(dim=-1))

    def step_frame(self, frames01, recurrent_states=None):
        state = self.encode_frames(frames01)
        if state.ndim == 3:
            if state.size(1) != 1:
                raise ValueError("step_frame accepts one frame per batch")
            state = state[:, 0]
        if recurrent_states is None:
            recurrent_states = [None] * self.n_layers
        next_recurrent = []
        for layer, cache in zip(self.context_layers, recurrent_states):
            state, next_cache, _ = layer.step(state, cache=cache)
            next_recurrent.append(next_cache)
        return self.score_states(state), next_recurrent, state

    def step_token(self, token_ids, recurrent_states=None):
        # Dataset/generation adapter. No token ID enters the semantic operators.
        return self.step_frame(self.frame_table[token_ids], recurrent_states)


class DetachedSemanticProbe(nn.Module):
    def __init__(self, dim, vocab_size):
        super().__init__()
        self.output = nn.Linear(dim, vocab_size - 1)

    def forward(self, binary_states):
        valid_logits = self.output(binary_states.detach())
        invalid_unk = torch.full_like(valid_logits[..., :1], -1e4)
        return torch.cat((invalid_unk, valid_logits), dim=-1)


# ============================================================
# Data and evaluation
# ============================================================

@dataclass
class DataBundle:
    char2idx: dict
    idx2char: dict
    text_ids: np.ndarray
    train_starts: np.ndarray
    val_ids: np.ndarray
    val_starts: np.ndarray
    frame_table: torch.Tensor
    common_val_start: int
    common_val_end: int


def load_data():
    if not os.path.exists(CORPUS_PATH):
        raise FileNotFoundError(f"corpus not found: {CORPUS_PATH}")
    print(f"[DATA] reading {CORPUS_PATH}")
    with open(CORPUS_PATH, "r", encoding="utf-8") as corpus_file:
        text = corpus_file.read(CORPUS_CHARS)
    if len(text) < DATA_CHARS:
        raise RuntimeError(f"corpus too short: {len(text):,} < {DATA_CHARS:,}")

    vocab_text = text[: min(VOCAB_CHARS, len(text))]
    chars = sorted(set(vocab_text))
    char2idx = {char: index + 1 for index, char in enumerate(chars)}
    char2idx["<UNK>"] = 0
    idx2char = {index: char for char, index in char2idx.items()}
    del vocab_text

    text_ids = np.fromiter(
        (char2idx.get(char, 0) for char in text), dtype=np.int32, count=len(text)
    )
    del text

    common_val_start = int(DATA_CHARS * 0.9)
    common_val_end = DATA_CHARS
    val_ids = text_ids[common_val_start:common_val_end]
    val_starts = np.arange(max(len(val_ids) - SEQ_LEN, 0), dtype=np.int64)

    prefix_ids = text_ids[:DATA_CHARS]
    all_starts = np.arange(0, len(prefix_ids) - SEQ_LEN, TRAIN_STRIDE, dtype=np.int64)
    keep = (
        (all_starts + SEQ_LEN + 1 <= common_val_start)
        | (all_starts >= common_val_end)
    )
    train_starts = all_starts[keep]
    frame_table = build_frame_table(idx2char)
    unk_rate = float((prefix_ids == 0).mean())
    if unk_rate != 0.0:
        raise RuntimeError(f"unexpected <UNK> inside fixed-vocabulary prefix: {unk_rate:.6%}")
    print(
        f"[DATA] vocab={len(char2idx):,} train_windows={len(train_starts):,} "
        f"val_windows={len(val_starts):,} unk={unk_rate:.6%}"
    )
    return DataBundle(
        char2idx=char2idx,
        idx2char=idx2char,
        text_ids=text_ids,
        train_starts=train_starts,
        val_ids=val_ids,
        val_starts=val_starts,
        frame_table=frame_table,
        common_val_start=common_val_start,
        common_val_end=common_val_end,
    )


def pack_batch(starts, ids_array):
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    sequences = ids_array[starts[:, None] + offsets[None, :]]
    x = torch.as_tensor(sequences[:, :-1], device=DEVICE, dtype=torch.long)
    y = torch.as_tensor(sequences[:, 1:], device=DEVICE, dtype=torch.long)
    return x, y


def raw_cross_entropy(logits, targets, reduction="mean"):
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        targets.reshape(-1),
        reduction=reduction,
    )


def training_cross_entropy(logits, targets):
    return F.cross_entropy(
        logits[..., 1:].reshape(-1, logits.size(-1) - 1),
        targets.reshape(-1) - 1,
        label_smoothing=LABEL_SMOOTHING,
    )


def make_lr_lambda(total_steps):
    def schedule(step):
        if step < WARMUP_STEPS:
            return max((step + 1) / WARMUP_STEPS, 1e-3)
        progress = (step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return schedule


def clamp_binary_latents(model):
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.clamp_(-1, 1)


def prototype_metrics(model):
    with torch.no_grad():
        prototypes = model.prototypes()[1:]  # <UNK> is never a valid output candidate.
        words = torch.round(prototypes.float() * (1 << WORD_FRAC_BITS)).to(
            device="cpu", dtype=torch.int8
        )
        unique = torch.unique(words, dim=0).size(0)
        unique_rate = unique / words.size(0)
        positive_rate = float((words > 0).float().mean().item())
        level_count = int(torch.unique(words).numel())
        register = model.output_register
        xor_positive_rate = float(
            (hard_sign(register.semantic_xor_mask[1:]) > 0).float().mean().item()
        )
        gain_mean = float(
            (
                importance_word(register.row_gain[1:])
                / ((1 << IMPORTANCE_BITS) - 1)
            ).mean().item()
        )
        bias_std = float(fixed_word(register.frame_bias[1:]).float().std().item())
    return {
        "unique_count": int(unique),
        "unique_rate": float(unique_rate),
        "positive_rate": positive_rate,
        "word_level_count": level_count,
        "semantic_xor_positive_rate": xor_positive_rate,
        "row_gain_mean": gain_mean,
        "frame_bias_std": bias_std,
    }


def evaluate(
    model,
    probe,
    starts,
    ids_array,
    sample_windows,
    seed,
    context_mode="full",
):
    rng = np.random.default_rng(seed)
    sample_count = min(sample_windows, len(starts))
    selected = rng.choice(len(starts), size=sample_count, replace=False)
    selected_starts = starts[selected]

    model.eval()
    probe.eval()
    glim_ce_sum = 0.0
    probe_ce_sum = 0.0
    token_count = 0
    glim_correct = 0
    probe_correct = 0
    agreement = 0
    frame_bit_correct = 0
    frame_bit_total = 0
    positive_count = 0
    state_count = 0
    flip_count = 0
    flip_total = 0
    sign_flip_count = 0
    sign_flip_total = 0
    identity_change_count = 0
    identity_change_total = 0
    primary_slot_correct = np.zeros(len(SLOT_SLICES), dtype=np.float64)
    primary_slot_total = np.zeros(len(SLOT_SLICES), dtype=np.float64)
    layer_write_sums = torch.zeros(model.n_layers, dtype=torch.float64)
    layer_memory_positive_sums = torch.zeros(model.n_layers, dtype=torch.float64)
    layer_read_sums = torch.zeros(model.n_layers, dtype=torch.float64)
    layer_flip_sums = torch.zeros(model.n_layers, dtype=torch.float64)
    layer_consensus_sums = torch.zeros(model.n_layers, dtype=torch.float64)
    layer_density_sums = torch.zeros(model.n_layers, dtype=torch.float64)
    diagnostic_weight = 0

    with torch.no_grad():
        for offset in range(0, len(selected_starts), EVAL_BATCH_SIZE):
            x, y = pack_batch(selected_starts[offset : offset + EVAL_BATCH_SIZE], ids_array)
            with autocast_ctx():
                glim_logits, states, diagnostics = model(
                    x,
                    return_diagnostics=True,
                    context_mode=context_mode,
                )
                identity = model.encode_ids(x)
                probe_logits = probe(states)
            glim_ce_sum += raw_cross_entropy(glim_logits, y, reduction="sum").item()
            probe_ce_sum += raw_cross_entropy(probe_logits, y, reduction="sum").item()
            token_count += y.numel()

            glim_pred = glim_logits.argmax(dim=-1)
            probe_pred = probe_logits.argmax(dim=-1)
            glim_correct += (glim_pred == y).sum().item()
            probe_correct += (probe_pred == y).sum().item()
            agreement += (glim_pred == probe_pred).sum().item()

            predicted_frames = model.frame_table[glim_pred]
            target_frames = model.frame_table[y]
            frame_bit_correct += (predicted_frames == target_frames).sum().item()
            frame_bit_total += predicted_frames.numel()
            for slot_index, (start, end) in enumerate(SLOT_SLICES):
                primary_slot_correct[slot_index] += (
                    predicted_frames[..., start:end] == target_frames[..., start:end]
                ).sum().item()
                primary_slot_total[slot_index] += target_frames[..., start:end].numel()

            positive_count += (states > 0).sum().item()
            state_count += states.numel()
            if states.size(1) > 1:
                flip_count += (states[:, 1:] != states[:, :-1]).sum().item()
                flip_total += states[:, 1:].numel()
                sign_flip_count += (
                    (states[:, 1:] >= 0) != (states[:, :-1] >= 0)
                ).sum().item()
                sign_flip_total += states[:, 1:].numel()
            identity_change_count += (states != identity).sum().item()
            identity_change_total += states.numel()
            batch_diagnostic_weight = states.size(0) * states.size(1)
            diagnostic_weight += batch_diagnostic_weight
            for layer_index, layer_diagnostics in enumerate(diagnostics):
                layer_write_sums[layer_index] += (
                    layer_diagnostics["write_rate"].cpu().double()
                    * batch_diagnostic_weight
                )
                layer_memory_positive_sums[layer_index] += (
                    layer_diagnostics["memory_positive_rate"].cpu().double()
                    * batch_diagnostic_weight
                )
                layer_read_sums[layer_index] += (
                    layer_diagnostics["read_rate"].cpu().double()
                    * batch_diagnostic_weight
                )
                layer_flip_sums[layer_index] += (
                    layer_diagnostics["flip_rate"].cpu().double()
                    * batch_diagnostic_weight
                )
                layer_consensus_sums[layer_index] += (
                    layer_diagnostics["evidence_consensus"].cpu().double()
                    * batch_diagnostic_weight
                )
                layer_density_sums[layer_index] += (
                    layer_diagnostics["evidence_density"].cpu().double()
                    * batch_diagnostic_weight
                )

    glim_ce = glim_ce_sum / max(token_count, 1)
    probe_ce = probe_ce_sum / max(token_count, 1)
    slot_bit_accuracy = {
        slot_name: float(primary_slot_correct[slot_index] / max(primary_slot_total[slot_index], 1))
        for slot_index, slot_name in enumerate(SLOT_NAMES)
    }
    return {
        "context_mode": context_mode,
        "windows": int(sample_count),
        "tokens": int(token_count),
        "glim_ce": float(glim_ce),
        "glim_bpc": float(glim_ce / math.log(2)),
        "glim_ppl": float(math.exp(min(glim_ce, 20))),
        "glim_accuracy": float(glim_correct / max(token_count, 1)),
        "probe_ce": float(probe_ce),
        "probe_bpc": float(probe_ce / math.log(2)),
        "probe_ppl": float(math.exp(min(probe_ce, 20))),
        "probe_accuracy": float(probe_correct / max(token_count, 1)),
        "glim_probe_agreement": float(agreement / max(token_count, 1)),
        "frame_bit_accuracy": float(frame_bit_correct / max(frame_bit_total, 1)),
        "state_positive_rate": float(positive_count / max(state_count, 1)),
        "state_flip_rate": float(flip_count / max(flip_total, 1)),
        "state_sign_flip_rate": float(
            sign_flip_count / max(sign_flip_total, 1)
        ),
        "state_identity_change_rate": float(
            identity_change_count / max(identity_change_total, 1)
        ),
        "slot_bit_accuracy": slot_bit_accuracy,
        "layer_write_rates": [
            float(value / max(diagnostic_weight, 1)) for value in layer_write_sums
        ],
        "layer_memory_positive_rates": [
            float(value / max(diagnostic_weight, 1))
            for value in layer_memory_positive_sums
        ],
        "layer_read_rates": [
            float(value / max(diagnostic_weight, 1)) for value in layer_read_sums
        ],
        "layer_bit_flip_rates": [
            float(value / max(diagnostic_weight, 1)) for value in layer_flip_sums
        ],
        "layer_evidence_consensus": [
            float(value / max(diagnostic_weight, 1))
            for value in layer_consensus_sums
        ],
        "layer_evidence_density": [
            float(value / max(diagnostic_weight, 1)) for value in layer_density_sums
        ],
        "output_valid_rate": 1.0,
    }


# ============================================================
# Verification and accounting
# ============================================================

def verify_binary_invariants(model, vocab_size):
    print("[VERIFY] fixed-word invariants, frame uniqueness, and full/step equivalence")
    model.eval()
    ids = torch.randint(0, vocab_size, (2, 9), device=model.frame_table.device)
    with torch.no_grad():
        logits_full, states_full = model(ids, return_states=True)
        logits_frames, states_frames = model.forward_frames(
            model.frame_table[ids], return_states=True
        )
        recurrent = None
        step_logits = []
        step_states = []
        for token_index in range(ids.size(1)):
            logits, recurrent, state = model.step_token(ids[:, token_index], recurrent)
            step_logits.append(logits)
            step_states.append(state)
        logits_step = torch.stack(step_logits, dim=1)
        states_step = torch.stack(step_states, dim=1)
        prototypes = model.prototypes()
        input_words = model.encode_ids(torch.arange(vocab_size, device=ids.device))
        row_ids = torch.arange(vocab_size, device=ids.device)
        row_logits = torch.full(
            (vocab_size, vocab_size), -100.0, device=ids.device
        )
        row_logits[row_ids, row_ids] = 100.0
        emitted_frames = model.logits_to_frames(row_logits)

    if not torch.equal(states_full, states_frames) or not torch.equal(
        logits_full, logits_frames
    ):
        raise AssertionError("token transport adapter changed direct GLIM-frame semantics")
    if not torch.equal(model.output_register.frame_addresses, model.frame_table):
        raise AssertionError("associative output rows lost their GLIM-frame addresses")
    if not torch.equal(emitted_frames, model.frame_table):
        raise AssertionError("output row selection did not emit its attached GLIM frame")

    scale = 1 << WORD_FRAC_BITS
    qmin = -(1 << (WORD_BITS - 1))
    qmax = (1 << (WORD_BITS - 1)) - 1
    for label, tensor in (
        ("states", states_full),
        ("step_states", states_step),
        ("input_words", input_words),
        ("output_words", prototypes),
    ):
        integer_words = torch.round(tensor.float() * scale)
        grid_error = (tensor.float() * scale - integer_words).abs().max().item()
        if grid_error > 1e-4:
            raise AssertionError(f"{label} escaped the fixed-word grid")
        if integer_words.min() < qmin or integer_words.max() > qmax:
            raise AssertionError(f"{label} escaped the {WORD_BITS}-bit range")

    input_unique = torch.unique(
        torch.round(input_words[1:].float() * scale).to(torch.int8), dim=0
    ).size(0)
    output_unique = torch.unique(
        torch.round(prototypes[1:].float() * scale).to(torch.int8), dim=0
    ).size(0)
    if input_unique != vocab_size - 1 or output_unique != vocab_size - 1:
        raise AssertionError("GLIM frame compilers are not injective on the active vocabulary")
    if torch.unique(torch.round(prototypes * scale)).numel() < 8:
        raise AssertionError("output compiler collapsed back to a one-bit code")

    state_error = (states_full.float() - states_step.float()).abs().max().item()
    logit_error = (logits_full.float() - logits_step.float()).abs().max().item()
    tolerance = 1.3e-1 if USE_AMP else 1e-5
    print(
        f"[VERIFY] state_err={state_error:.2e} logit_err={logit_error:.2e} "
        f"levels={torch.unique(torch.round(prototypes * scale)).numel()} "
        f"tolerance={tolerance:.1e}"
    )
    if state_error > tolerance or logit_error > tolerance:
        raise AssertionError("full forward and recurrent step disagree")


def efficiency_summary(model, probe, vocab_size):
    bit_linears = [module for module in model.modules() if isinstance(module, BitSliceLinear)]
    binary_weight_parameters = sum(module.weight.numel() for module in bit_linears)
    fixed_bias_parameters = sum(
        module.bias.numel() for module in bit_linears if module.bias is not None
    )
    register = model.output_register
    associative_bit_parameters = register.semantic_xor_mask.numel()
    associative_gain_parameters = register.row_gain.numel()
    associative_bias_parameters = register.frame_bias.numel()
    binary_parameters = (
        binary_weight_parameters
        + fixed_bias_parameters
        + associative_bit_parameters
        + associative_gain_parameters
        + associative_bias_parameters
    )
    packed_parameter_bits = (
        binary_weight_parameters
        + WORD_BITS * fixed_bias_parameters
        + associative_bit_parameters
        + IMPORTANCE_BITS * associative_gain_parameters
        + WORD_BITS * associative_bias_parameters
    )
    float_probe_parameters = sum(parameter.numel() for parameter in probe.parameters())
    linear_weight_ops = sum(module.weight.numel() for module in bit_linears)
    output_word_ops = (vocab_size - 1) * model.dim * WORD_BITS * WORD_BITS
    xnor_ops_per_token = linear_weight_ops * WORD_BITS + output_word_ops
    counter_ops = model.n_layers * 4 * model.dim
    # Target packed state: signed A needs 18 bits at the longest decay bank;
    # unsigned B needs 12. The current torch scaffold stores both as float32.
    accumulator_bits_per_layer = model.dim * (18 + 12)
    position_bits_per_layer = 16
    context_cache_bits = model.n_layers * (
        accumulator_bits_per_layer + position_bits_per_layer
    )
    return {
        "binary_core_parameters": int(binary_parameters),
        "parameter_ratio_vs_glim2": float(
            binary_parameters / GLIM2_BINARY_PARAMETER_REFERENCE
        ),
        "binary_weight_parameters": int(binary_weight_parameters),
        "fixed_bias_parameters": int(fixed_bias_parameters),
        "frame_associative_bit_parameters": int(associative_bit_parameters),
        "frame_associative_gain_parameters": int(associative_gain_parameters),
        "frame_associative_bias_parameters": int(associative_bias_parameters),
        "binary_core_packed_bytes": int(math.ceil(packed_parameter_bits / 8)),
        "float_probe_parameters_excluded_from_core": int(float_probe_parameters),
        "xnor_eligible_ops_per_token": int(xnor_ops_per_token),
        "actual_packed_xnor_ops_per_token": 0,
        "binary_counter_updates_per_token": int(counter_ops),
        "simulation_backend": (
            "torch STE bit-sliced words + float32 simulation of dyadic A/B"
        ),
        "semantic_word_bits": WORD_BITS,
        "importance_bits": IMPORTANCE_BITS,
        "time_horizons": list(TIME_HORIZONS),
        "horizon_rotation_steps": list(HORIZON_ROTATION_STEPS),
        "memory_decay_shifts": list(MEMORY_DECAY_SHIFTS),
        "memory_half_lives": [
            float(math.log(0.5) / math.log(1.0 - 2.0 ** (-shift)))
            for shift in MEMORY_DECAY_SHIFTS
        ],
        "accumulator_bits_per_layer": int(accumulator_bits_per_layer),
        "simulated_accumulator_dtype": "float32",
        "target_packed_accumulator_bits": {"signed_a": 18, "unsigned_b": 12},
        "position_bits_per_layer": int(position_bits_per_layer),
        "context_cache_bits": int(context_cache_bits),
        "context_cache_bytes": int(math.ceil(context_cache_bits / 8)),
        "transformer_kv_cache_bytes": 0,
        "binary_trace_cache_bytes": int(math.ceil(context_cache_bits / 8)),
    }


def sample_next(logits, generator, unk_id=0):
    logits = logits.float().clone()
    logits[..., unk_id] = -torch.inf
    logits = logits / GEN_TEMPERATURE
    k = min(GEN_TOP_K, logits.size(-1))
    values, indices = torch.topk(logits, k=k, dim=-1)
    probabilities = torch.softmax(values, dim=-1)
    sampled_local = torch.multinomial(probabilities, 1, generator=generator)
    return indices.gather(-1, sampled_local).squeeze(-1)


def generate(model, probe, prompt, char2idx, idx2char, head, greedy=False):
    if head not in ("glim", "probe"):
        raise ValueError(f"unknown generation head: {head}")
    model.eval()
    probe.eval()
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(GEN_SEED)
    token_ids = [char2idx.get(char, 0) for char in prompt]
    if not token_ids:
        token_ids = [char2idx.get(" ", 0)]

    recurrent = None
    logits = None
    with torch.no_grad():
        for token_id in token_ids:
            token = torch.tensor([token_id], device=DEVICE)
            with autocast_ctx():
                core_logits, recurrent, state = model.step_token(token, recurrent)
                logits = core_logits if head == "glim" else probe(state)
        generated = list(prompt)
        for _ in range(GEN_MAX_NEW_TOKENS):
            if greedy:
                next_logits = logits.float().clone()
                next_logits[..., 0] = -torch.inf
                next_id = next_logits.argmax(dim=-1).item()
            else:
                next_id = sample_next(logits, generator).item()
            generated.append(idx2char.get(next_id, ""))
            token = torch.tensor([next_id], device=DEVICE)
            with autocast_ctx():
                core_logits, recurrent, state = model.step_token(token, recurrent)
                logits = core_logits if head == "glim" else probe(state)
    return "".join(generated)


def repeat4(text):
    if len(text) < 4:
        return 0.0
    grams = [text[index : index + 4] for index in range(len(text) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


def dominant_char_ratio(text):
    if not text:
        return 1.0
    values, counts = np.unique(list(text), return_counts=True)
    del values
    return float(counts.max() / len(text))


def unique_char_ratio(text):
    return len(set(text)) / max(len(text), 1)


def _ngram_set(text, width=6):
    compact = "".join(text.split())
    if len(compact) < width:
        return set()
    return {
        compact[index : index + width]
        for index in range(len(compact) - width + 1)
    }


def pairwise_ngram_jaccard(texts, width=6):
    sets = [_ngram_set(text, width) for text in texts]
    scores = []
    for left in range(len(sets)):
        for right in range(left + 1, len(sets)):
            union = sets[left] | sets[right]
            scores.append(len(sets[left] & sets[right]) / max(len(union), 1))
    return float(np.mean(scores)) if scores else 0.0


def suffix_cycle_ratio(text, window=96, max_period=32):
    compact = "".join(text.split())[-window:]
    if len(compact) < 8:
        return 0.0
    best = 0.0
    for period in range(2, min(max_period, len(compact) // 2) + 1):
        comparisons = len(compact) - period
        matches = sum(
            compact[index] == compact[index - period]
            for index in range(period, len(compact))
        )
        best = max(best, matches / max(comparisons, 1))
    return best


def generation_collapse_metrics(step_generations):
    continuations = [
        heads["glim"]["greedy"][len(prompt) :]
        for prompt, heads in step_generations.items()
    ]
    metrics = {
        "repeat4": float(np.mean([repeat4(text) for text in continuations])),
        "dominant_char_ratio": float(
            np.mean([dominant_char_ratio(text) for text in continuations])
        ),
        "unique_char_ratio": float(
            np.mean([unique_char_ratio(text) for text in continuations])
        ),
        "suffix_cycle_ratio": float(
            np.mean([suffix_cycle_ratio(text) for text in continuations])
        ),
        "pairwise_6gram_jaccard": pairwise_ngram_jaccard(continuations),
    }
    metrics["gates"] = {
        "repeat4": metrics["repeat4"] <= REPEAT4_GATE,
        "suffix_cycle": metrics["suffix_cycle_ratio"] <= SUFFIX_CYCLE_GATE,
        "cross_prompt": (
            metrics["pairwise_6gram_jaccard"] <= CROSS_PROMPT_6GRAM_GATE
        ),
        "unique": metrics["unique_char_ratio"] >= UNIQUE_CHAR_GATE,
    }
    metrics["pass"] = all(metrics["gates"].values())
    return metrics


# ============================================================
# GLIM3 07: frozen checkpoint closed-loop source diagnostic
# ============================================================

def _torch_load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _module_digest(*modules):
    digest = hashlib.sha256()
    for module in modules:
        for name, tensor in sorted(module.state_dict().items()):
            value = tensor.detach().cpu().contiguous().reshape(-1)
            digest.update(name.encode("utf-8"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
            digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_frozen_source(data):
    if not os.path.exists(SOURCE_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"GLIM3_05 checkpoint not found: {SOURCE_CHECKPOINT_PATH}"
        )
    payload = _torch_load_checkpoint(SOURCE_CHECKPOINT_PATH)
    required = {"model_state", "probe_state", "char2idx", "result"}
    missing = sorted(required - set(payload))
    if missing:
        raise KeyError(f"GLIM3_05 checkpoint missing keys: {missing}")

    source_result = payload["result"]
    if source_result.get("code_version") != "GLIM3_05":
        raise AssertionError(
            "07 must start from the exact GLIM3_05 language anchor checkpoint"
        )
    if payload["char2idx"] != data.char2idx:
        raise AssertionError(
            "corpus-derived vocabulary differs from the checkpoint vocabulary"
        )

    model = GLIMBitWordLM(data.frame_table.to(DEVICE)).to(DEVICE)
    probe = DetachedSemanticProbe(BINARY_DIM, len(data.char2idx)).to(DEVICE)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
    model.requires_grad_(False).eval()
    probe.requires_grad_(False).eval()

    source_bpc = float(source_result["validation"]["glim_bpc"])
    source_probe_bpc = float(source_result["validation"]["probe_bpc"])
    if abs(source_bpc - HISTORICAL_08_BPC) > REPRODUCTION_BPC_TOLERANCE:
        raise AssertionError(
            f"source checkpoint BPC {source_bpc:.4f} is not the 05 anchor"
        )
    print(
        f"[SOURCE] {SOURCE_CHECKPOINT_PATH} | GLIM BPC={source_bpc:.4f} "
        f"probe BPC={source_probe_bpc:.4f} | strict-load=PASS vocab=PASS"
    )
    return model, probe, source_result


def _distribution_stats(logits):
    valid_logits = logits.float()[..., 1:]
    probabilities = torch.softmax(valid_logits, dim=-1)
    log_probabilities = torch.log_softmax(valid_logits, dim=-1)
    entropy = -(probabilities * log_probabilities).sum(dim=-1)
    top_values, _ = probabilities.topk(k=2, dim=-1)
    return {
        "entropy_nats": float(entropy.item()),
        "effective_vocabulary": float(torch.exp(entropy).item()),
        "top1_probability": float(top_values[..., 0].item()),
        "top1_top2_margin": float(
            (top_values[..., 0] - top_values[..., 1]).item()
        ),
    }


def _prediction_token(logits, decode_mode, generator):
    if decode_mode == "sample":
        return int(sample_next(logits, generator).item())
    if decode_mode != "greedy":
        raise ValueError(f"unknown decode mode: {decode_mode}")
    scores = logits.float().clone()
    scores[..., 0] = -torch.inf
    return int(scores.argmax(dim=-1).item())


def _chosen_nll(logits, token_id):
    return float(-torch.log_softmax(logits.float(), dim=-1)[0, token_id].item())


def _state_codes(state, coarse_bins=32):
    words = torch.round(state.detach().float() * (1 << WORD_FRAC_BITS))
    words = words.clamp(-128, 127).to(torch.int8).cpu().numpy()[0]
    if words.size % coarse_bins != 0:
        raise AssertionError("binary dimension must divide the coarse signature bins")
    coarse = words.reshape(coarse_bins, -1).mean(axis=1).astype(np.float32)
    fixed_signature = words.tobytes()
    coarse_signature = np.packbits(coarse >= 0).tobytes()
    return words, coarse, fixed_signature, coarse_signature


def _step_digest(state_words, glim_logits, probe_logits):
    digest = hashlib.blake2b(digest_size=16)
    digest.update(state_words.tobytes())
    digest.update(glim_logits.detach().float().cpu().numpy().tobytes())
    digest.update(probe_logits.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def _mean_or_zero(values):
    return float(np.mean(values)) if values else 0.0


def _effective_rank(features):
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        return 1.0
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    energy = singular_values * singular_values
    if energy.sum() <= 0:
        return 1.0
    probabilities = energy / energy.sum()
    probabilities = probabilities[probabilities > 0]
    return float(np.exp(-(probabilities * np.log(probabilities)).sum()))


def _word_ngram_repeat(text, width):
    words = text.split()
    if len(words) < width:
        return 0.0
    grams = [tuple(words[index : index + width]) for index in range(len(words) - width + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def _trajectory_text_metrics(text, token_ids):
    return {
        "repeat4": repeat4(text),
        "suffix_cycle_ratio": suffix_cycle_ratio(text),
        "dominant_char_ratio": dominant_char_ratio(text),
        "unique_char_ratio": unique_char_ratio(text),
        "unique_token_ratio": len(set(token_ids)) / max(len(token_ids), 1),
        "word_bigram_repeat": _word_ngram_repeat(text, 2),
        "word_trigram_repeat": _word_ngram_repeat(text, 3),
    }


def run_closed_loop(
    model,
    probe,
    prompt,
    char2idx,
    idx2char,
    driver_head,
    decode_mode,
    seed,
):
    if driver_head not in ("glim", "probe"):
        raise ValueError(f"unknown driver head: {driver_head}")
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)
    prompt_ids = [char2idx.get(char, 0) for char in prompt]
    if not prompt_ids:
        prompt_ids = [char2idx.get(" ", 0)]
    if 0 in prompt_ids:
        raise AssertionError(f"diagnostic prompt contains checkpoint OOV: {prompt!r}")

    recurrent = None
    scorer_series = {
        "glim": {
            "entropy_nats": [],
            "effective_vocabulary": [],
            "top1_probability": [],
            "top1_top2_margin": [],
            "chosen_nll": [],
        },
        "probe": {
            "entropy_nats": [],
            "effective_vocabulary": [],
            "top1_probability": [],
            "top1_top2_margin": [],
            "chosen_nll": [],
        },
    }
    fixed_signatures = []
    coarse_signatures = []
    coarse_features = []
    state_words = []
    step_digests = []
    generated_ids = []
    generated_chars = []
    argmax_agreements = []
    previous_sign = None
    adjacent_flips = []
    positive_rates = []

    with torch.inference_mode():
        for token_id in prompt_ids:
            token = torch.tensor([token_id], device=DEVICE)
            with autocast_ctx():
                core_logits, recurrent, state = model.step_token(token, recurrent)

        for _ in range(GEN_MAX_NEW_TOKENS):
            with autocast_ctx():
                probe_logits = probe(state)
            glim_logits = core_logits
            glim_stats = _distribution_stats(glim_logits)
            probe_stats = _distribution_stats(probe_logits)
            for key, value in glim_stats.items():
                scorer_series["glim"][key].append(value)
            for key, value in probe_stats.items():
                scorer_series["probe"][key].append(value)

            glim_argmax = int(glim_logits[..., 1:].argmax(dim=-1).item()) + 1
            probe_argmax = int(probe_logits[..., 1:].argmax(dim=-1).item()) + 1
            argmax_agreements.append(float(glim_argmax == probe_argmax))
            driver_logits = glim_logits if driver_head == "glim" else probe_logits
            next_id = _prediction_token(driver_logits, decode_mode, generator)
            generated_ids.append(next_id)
            generated_chars.append(idx2char.get(next_id, ""))
            scorer_series["glim"]["chosen_nll"].append(
                _chosen_nll(glim_logits, next_id)
            )
            scorer_series["probe"]["chosen_nll"].append(
                _chosen_nll(probe_logits, next_id)
            )

            words, coarse, fixed_signature, coarse_signature = _state_codes(state)
            state_words.append(words)
            coarse_features.append(coarse)
            fixed_signatures.append(fixed_signature)
            coarse_signatures.append(coarse_signature)
            step_digests.append(_step_digest(words, glim_logits, probe_logits))
            current_sign = words >= 0
            if previous_sign is not None:
                adjacent_flips.append(float(np.mean(current_sign != previous_sign)))
            previous_sign = current_sign
            positive_rates.append(float(current_sign.mean()))

            token = torch.tensor([next_id], device=DEVICE)
            with autocast_ctx():
                core_logits, recurrent, state = model.step_token(token, recurrent)

    continuation = "".join(generated_chars)
    scorer_summary = {
        head: {key: _mean_or_zero(values) for key, values in series.items()}
        for head, series in scorer_series.items()
    }
    state_summary = {
        "fixed_word_unique_ratio": len(set(fixed_signatures)) / len(fixed_signatures),
        "coarse_sign_unique_ratio": len(set(coarse_signatures)) / len(coarse_signatures),
        "adjacent_sign_flip_rate": _mean_or_zero(adjacent_flips),
        "positive_rate": _mean_or_zero(positive_rates),
        "coarse_effective_rank": _effective_rank(coarse_features),
    }
    return {
        "prompt": prompt,
        "driver_head": driver_head,
        "decode_mode": decode_mode,
        "seed": int(seed),
        "continuation": continuation,
        "text": prompt + continuation,
        "text_metrics": _trajectory_text_metrics(continuation, generated_ids),
        "state_metrics": state_summary,
        "scorers": scorer_summary,
        "head_argmax_agreement": _mean_or_zero(argmax_agreements),
        "_generated_ids": generated_ids,
        "_step_digests": step_digests,
    }


def verify_replay_equivalence(model, probe, run, char2idx):
    prompt_ids = [char2idx[char] for char in run["prompt"]]
    recurrent = None
    with torch.inference_mode():
        for token_id in prompt_ids:
            token = torch.tensor([token_id], device=DEVICE)
            with autocast_ctx():
                core_logits, recurrent, state = model.step_token(token, recurrent)
        for step, next_id in enumerate(run["_generated_ids"]):
            with autocast_ctx():
                probe_logits = probe(state)
            words, _, _, _ = _state_codes(state)
            actual = _step_digest(words, core_logits, probe_logits)
            if actual != run["_step_digests"][step]:
                raise AssertionError(
                    f"online/replay trajectory differs at step {step}"
                )
            token = torch.tensor([next_id], device=DEVICE)
            with autocast_ctx():
                core_logits, recurrent, state = model.step_token(token, recurrent)


def _summary_stats(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()) if array.size else 0.0,
        "std": float(array.std()) if array.size else 0.0,
        "min": float(array.min()) if array.size else 0.0,
        "max": float(array.max()) if array.size else 0.0,
    }


def summarize_arm(runs):
    text_keys = sorted(runs[0]["text_metrics"])
    state_keys = sorted(runs[0]["state_metrics"])
    scorer_keys = sorted(runs[0]["scorers"]["glim"])
    by_seed = {}
    for run in runs:
        by_seed.setdefault(run["seed"], []).append(run["continuation"])
    cross_prompt = [
        pairwise_ngram_jaccard(texts, width=6)
        for texts in by_seed.values()
        if len(texts) > 1
    ]
    return {
        "runs": len(runs),
        "text": {
            key: _summary_stats([run["text_metrics"][key] for run in runs])
            for key in text_keys
        },
        "state": {
            key: _summary_stats([run["state_metrics"][key] for run in runs])
            for key in state_keys
        },
        "scorers": {
            head: {
                key: _summary_stats([run["scorers"][head][key] for run in runs])
                for key in scorer_keys
            }
            for head in ("glim", "probe")
        },
        "head_argmax_agreement": _summary_stats(
            [run["head_argmax_agreement"] for run in runs]
        ),
        "pairwise_6gram_jaccard": _summary_stats(cross_prompt),
    }


def classify_source(arm_summaries, all_runs):
    glim_greedy = arm_summaries["glim_greedy"]
    glim_sample = arm_summaries["glim_sample"]
    probe_greedy = arm_summaries["probe_greedy"]
    probe_sample = arm_summaries["probe_sample"]

    def mean(summary, section, key):
        return summary[section][key]["mean"]

    gg_repeat = mean(glim_greedy, "text", "repeat4")
    gs_repeat = mean(glim_sample, "text", "repeat4")
    pg_repeat = mean(probe_greedy, "text", "repeat4")
    ps_repeat = mean(probe_sample, "text", "repeat4")
    repeat_driver_gain = gg_repeat - pg_repeat
    glim_sampling_escape = gg_repeat - gs_repeat
    probe_sampling_escape = pg_repeat - ps_repeat
    state_driver_gain = (
        mean(probe_greedy, "state", "coarse_sign_unique_ratio")
        - mean(glim_greedy, "state", "coarse_sign_unique_ratio")
    )
    state_sampling_gain = (
        mean(glim_sample, "state", "coarse_sign_unique_ratio")
        - mean(glim_greedy, "state", "coarse_sign_unique_ratio")
    )

    ratios = []
    margin_gaps = []
    for run in all_runs:
        glim_ev = run["scorers"]["glim"]["effective_vocabulary"]
        probe_ev = run["scorers"]["probe"]["effective_vocabulary"]
        ratios.append(probe_ev / max(glim_ev, 1e-12))
        margin_gaps.append(
            run["scorers"]["glim"]["top1_top2_margin"]
            - run["scorers"]["probe"]["top1_top2_margin"]
        )
    same_state_ev_ratio = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-12)))))
    same_state_margin_gap = _mean_or_zero(margin_gaps)

    output_support = (
        same_state_ev_ratio >= MIN_EFFECTIVE_VOCAB_RATIO
        and repeat_driver_gain >= MIN_REPEAT4_EFFECT
    )
    both_greedy_repeat = min(gg_repeat, pg_repeat) >= HIGH_REPEAT4_LINE
    both_sample_repeat = min(gs_repeat, ps_repeat) >= HIGH_REPEAT4_LINE
    both_states_low = max(
        mean(glim_greedy, "state", "coarse_sign_unique_ratio"),
        mean(probe_greedy, "state", "coarse_sign_unique_ratio"),
    ) <= LOW_STATE_UNIQUE_LINE
    body_support = (
        both_greedy_repeat
        and abs(repeat_driver_gain) < MIN_REPEAT4_EFFECT
        and (both_sample_repeat or both_states_low)
    )
    head_concentration_small = (
        1.0 / MIN_EFFECTIVE_VOCAB_RATIO
        < same_state_ev_ratio
        < MIN_EFFECTIVE_VOCAB_RATIO
    )
    feedback_support = (
        head_concentration_small
        and (
            abs(repeat_driver_gain) >= MIN_REPEAT4_EFFECT
            and abs(state_driver_gain) >= MIN_STATE_DIVERSITY_EFFECT
            or glim_sampling_escape >= MIN_REPEAT4_EFFECT
            and state_sampling_gain >= MIN_STATE_DIVERSITY_EFFECT
        )
    )

    support_count = sum((output_support, body_support, feedback_support))
    if support_count > 1:
        verdict = "INCONCLUSIVE_MULTIPLE_SUPPORT"
        next_step = "복수 원인이 동시에 발화했으므로 단일 처방 자동 승인 없음"
    elif output_support:
        verdict = "OUTPUT_READOUT_CANDIDATE"
        next_step = (
            "05 몸통을 고정하고 frame register의 점수 집중만 단일변수로 수정"
        )
    elif body_support:
        verdict = "BODY_STATE_CANDIDATE"
        next_step = (
            "05 frame register를 고정하고 이진 상태전이의 basin 형성만 수정"
        )
    elif feedback_support:
        verdict = "STATE_READOUT_FEEDBACK_CANDIDATE"
        next_step = (
            "몸통/출력 단독 수술 금지; 선택된 frame이 다음 상태를 잠그는 폐루프 규칙 수정"
        )
    else:
        verdict = "INCONCLUSIVE"
        next_step = "처방 자동 승인 없음; 저장된 교차 궤적에서 분기선 재검토"

    evidence = {
        "glim_greedy_repeat4": gg_repeat,
        "glim_sample_repeat4": gs_repeat,
        "probe_greedy_repeat4": pg_repeat,
        "probe_sample_repeat4": ps_repeat,
        "repeat_driver_gain_glim_minus_probe": repeat_driver_gain,
        "glim_sampling_escape": glim_sampling_escape,
        "probe_sampling_escape": probe_sampling_escape,
        "same_state_probe_over_glim_effective_vocab": same_state_ev_ratio,
        "same_state_glim_minus_probe_top1_margin": same_state_margin_gap,
        "state_driver_unique_gain_probe_minus_glim": state_driver_gain,
        "state_sampling_unique_gain": state_sampling_gain,
        "output_support": bool(output_support),
        "body_support": bool(body_support),
        "feedback_support": bool(feedback_support),
    }
    return verdict, next_step, evidence


def verify_metric_counterexamples():
    text = "가나다라가나다라가나다라"
    if repeat4(text) <= 0.0 or suffix_cycle_ratio(text) <= 0.0:
        raise AssertionError("repetition metrics missed a periodic counterexample")
    diverse = "가나다라마바사아자차카타파하"
    if repeat4(diverse) != 0.0:
        raise AssertionError("repeat4 reports repetition on a unique sequence")
    features = np.eye(8, dtype=np.float32)
    # Centering an 8x8 identity removes the all-ones direction, so rank is seven.
    if _effective_rank(features) < 6.9:
        raise AssertionError("state effective-rank verifier failed")
    print("[VERIFY-07-METRICS] counterexamples passed")


def verify_decision_rules():
    def summary(repeat_value, state_unique):
        return {
            "text": {"repeat4": {"mean": repeat_value}},
            "state": {"coarse_sign_unique_ratio": {"mean": state_unique}},
        }

    def runs(probe_over_glim):
        return [{
            "scorers": {
                "glim": {
                    "effective_vocabulary": 10.0,
                    "top1_top2_margin": 0.20,
                },
                "probe": {
                    "effective_vocabulary": 10.0 * probe_over_glim,
                    "top1_top2_margin": 0.10,
                },
            }
        }]

    cases = {
        "OUTPUT_READOUT_CANDIDATE": (
            {
                "glim_greedy": summary(0.60, 0.70),
                "glim_sample": summary(0.30, 0.80),
                "probe_greedy": summary(0.35, 0.75),
                "probe_sample": summary(0.25, 0.80),
            },
            runs(1.50),
        ),
        "BODY_STATE_CANDIDATE": (
            {
                "glim_greedy": summary(0.60, 0.20),
                "glim_sample": summary(0.55, 0.25),
                "probe_greedy": summary(0.58, 0.22),
                "probe_sample": summary(0.54, 0.24),
            },
            runs(1.00),
        ),
        "STATE_READOUT_FEEDBACK_CANDIDATE": (
            {
                "glim_greedy": summary(0.60, 0.40),
                "glim_sample": summary(0.30, 0.60),
                "probe_greedy": summary(0.40, 0.60),
                "probe_sample": summary(0.25, 0.65),
            },
            runs(1.00),
        ),
        "INCONCLUSIVE": (
            {
                "glim_greedy": summary(0.20, 0.80),
                "glim_sample": summary(0.18, 0.82),
                "probe_greedy": summary(0.19, 0.81),
                "probe_sample": summary(0.17, 0.83),
            },
            runs(1.00),
        ),
    }
    for expected, (summaries, synthetic_runs) in cases.items():
        actual, _, _ = classify_source(summaries, synthetic_runs)
        if actual != expected:
            raise AssertionError(
                f"decision-rule counterexample: expected {expected}, got {actual}"
            )
    print("[VERIFY-07-DECISION] four causal branches passed")


def verify_synthetic_closed_loop():
    global GEN_MAX_NEW_TOKENS
    original_steps = GEN_MAX_NEW_TOKENS
    reset_rng(SEED + 707, "07_synthetic")
    try:
        GEN_MAX_NEW_TOKENS = 6
        frame_table = torch.zeros(5, TOTAL_BITS, dtype=torch.float32, device=DEVICE)
        for row in range(1, 5):
            frame_table[row, row - 1] = 1
            frame_table[row, 10 + row] = 1
        model = GLIMBitWordLM(frame_table, dim=64, n_layers=2).to(DEVICE)
        probe = DetachedSemanticProbe(64, 5).to(DEVICE)
        model.requires_grad_(False).eval()
        probe.requires_grad_(False).eval()
        char2idx = {"a": 1, "b": 2, "c": 3, " ": 4}
        idx2char = {value: key for key, value in char2idx.items()}
        digest_before = _module_digest(model, probe)
        for driver_head in ("glim", "probe"):
            for decode_mode in ("greedy", "sample"):
                run = run_closed_loop(
                    model,
                    probe,
                    "ab",
                    char2idx,
                    idx2char,
                    driver_head,
                    decode_mode,
                    SEED + 708,
                )
                verify_replay_equivalence(model, probe, run, char2idx)
                if len(run["_generated_ids"]) != GEN_MAX_NEW_TOKENS:
                    raise AssertionError("synthetic trajectory length mismatch")
        if _module_digest(model, probe) != digest_before:
            raise AssertionError("synthetic diagnostic mutated frozen parameters")
        print("[VERIFY-07-E2E] four frozen paths and exact replay passed")
    finally:
        GEN_MAX_NEW_TOKENS = original_steps


def _json_ready_run(run):
    return {key: value for key, value in run.items() if not key.startswith("_")}


def _atomic_json_dump(payload, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as results_file:
        json.dump(payload, results_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def run_diagnostic(data):
    verify_metric_counterexamples()
    verify_decision_rules()
    verify_synthetic_closed_loop()
    model, probe, source_result = load_frozen_source(data)
    parameter_digest_before = _module_digest(model, probe)
    runtime_eval = evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        VERIFY_VAL_WINDOWS,
        SEED + 17000,
    )
    print(
        f"[VERIFY-07-CHECKPOINT] windows={VERIFY_VAL_WINDOWS} "
        f"GLIM BPC={runtime_eval['glim_bpc']:.4f} "
        f"probe BPC={runtime_eval['probe_bpc']:.4f}"
    )
    print(
        f"[07-MEMORY] transient logits=2x{len(data.char2idx)}xFP32 "
        f"retained state/run={GEN_MAX_NEW_TOKENS * BINARY_DIM} bytes | "
        "VxV=0 training-graph=0 backward=0 optimizer=0"
    )

    arms = {
        "glim_greedy": ("glim", "greedy", (GEN_SEED,)),
        "glim_sample": ("glim", "sample", SAMPLE_SEEDS),
        "probe_greedy": ("probe", "greedy", (GEN_SEED,)),
        "probe_sample": ("probe", "sample", SAMPLE_SEEDS),
    }
    arm_runs = {name: [] for name in arms}
    replay_verified = set()
    for arm_name, (driver_head, decode_mode, seeds) in arms.items():
        for seed in seeds:
            for prompt in PROMPTS:
                run = run_closed_loop(
                    model,
                    probe,
                    prompt,
                    data.char2idx,
                    data.idx2char,
                    driver_head,
                    decode_mode,
                    seed,
                )
                verify_key = (arm_name, seed)
                if prompt == PROMPTS[0] and verify_key not in replay_verified:
                    verify_replay_equivalence(model, probe, run, data.char2idx)
                    replay_verified.add(verify_key)
                arm_runs[arm_name].append(run)
                if decode_mode == "greedy" or seed == SAMPLE_SEEDS[0]:
                    print(f"[07-GEN/{arm_name}/{seed}] {run['text']}")

    arm_summaries = {
        arm_name: summarize_arm(runs) for arm_name, runs in arm_runs.items()
    }
    all_runs = [run for runs in arm_runs.values() for run in runs]
    verdict, next_step, evidence = classify_source(arm_summaries, all_runs)
    parameter_digest_after = _module_digest(model, probe)
    if parameter_digest_after != parameter_digest_before:
        raise AssertionError("frozen diagnostic mutated model or probe parameters")

    source_validation = source_result["validation"]
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Is GLIM3_05 phrase repetition caused by readout concentration, "
            "body-state collapse, or state-readout closed-loop feedback?"
        ),
        "source": {
            "checkpoint": SOURCE_CHECKPOINT_PATH,
            "code_version": source_result["code_version"],
            "glim_bpc": float(source_validation["glim_bpc"]),
            "probe_bpc": float(source_validation["probe_bpc"]),
            "generation_metrics": source_result.get("generation_metrics"),
        },
        "pre_registered_lines": {
            "minimum_repeat4_effect": MIN_REPEAT4_EFFECT,
            "minimum_effective_vocabulary_ratio": MIN_EFFECTIVE_VOCAB_RATIO,
            "minimum_state_diversity_effect": MIN_STATE_DIVERSITY_EFFECT,
            "high_repeat4": HIGH_REPEAT4_LINE,
            "low_state_unique": LOW_STATE_UNIQUE_LINE,
        },
        "runtime_checkpoint_verification": runtime_eval,
        "arms": arm_summaries,
        "evidence": evidence,
        "verdict": verdict,
        "next": next_step,
        "invariants": {
            "parameter_digest_unchanged": True,
            "strict_checkpoint_load": True,
            "vocabulary_match": True,
            "online_replay_equivalence": True,
            "training_steps": 0,
            "backward_calls": 0,
            "optimizer_bytes": 0,
            "vocab_square_allocations": 0,
            "packed_xnor_executed": 0,
        },
        "runs": {
            arm_name: [_json_ready_run(run) for run in runs]
            for arm_name, runs in arm_runs.items()
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)

    print("\n" + "=" * 118)
    print("GLIM3 07 - SAMPLE/GREEDY CLOSED-LOOP SOURCE VERDICT")
    print("=" * 118)
    for arm_name in arms:
        summary = arm_summaries[arm_name]
        print(
            f"[{arm_name}] repeat4={summary['text']['repeat4']['mean']:.4f} "
            f"cycle={summary['text']['suffix_cycle_ratio']['mean']:.4f} "
            f"unique={summary['text']['unique_char_ratio']['mean']:.4f} "
            f"state-unique={summary['state']['coarse_sign_unique_ratio']['mean']:.4f}"
        )
    print(
        f"same-state probe/GLIM effective-vocab="
        f"{evidence['same_state_probe_over_glim_effective_vocab']:.3f}x | "
        f"driver repeat gain={evidence['repeat_driver_gain_glim_minus_probe']:+.4f} | "
        f"sampling escape={evidence['glim_sampling_escape']:+.4f}"
    )
    print(
        "training=0 | backward=0 | optimizer=0 | parameter-change=0 | "
        "packed-XNOR executed=0"
    )
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def main():
    print(f"[DEVICE] {DEVICE} | AMP={USE_AMP} dtype={AMP_DTYPE}")
    print("[MODE] frozen GLIM3_05 closed-loop diagnostic; no training")
    data = load_data()
    run_diagnostic(data)


if __name__ == "__main__":
    main()
