#!/usr/bin/env python3
# ============================================================
# GLIM3 601 - GLIM3 101 이진 코어 + 이진 다음-개념 예측 스카우트
# ============================================================
#
# 이 파일 앞부분은 체크포인트와 정확히 맞는 GLIM3 101 원본 코어다.
# 맨 아래 GLIM3 601 진입점이 101 원본 진입점을 대신 실행한다.
#
# 고정:
#   - 결정적/가역적 GLIM 58비트 입력과 GLIM frame-addressed 출력
#   - 512차원 6비트 fixed-word 상태, 6개 이진 의미 재귀층
#   - 동일 초기 가중치, seed=42, seq=256, batch=512, stride=8, EP1
#   - 200M 고정 vocabulary, 공통 validation [45M,50M)
#
# 독립 트랙:
#   - 100M: 공통 val을 제외한 95M, 새 초기화 EP1
#   - 200M: 공통 val을 제외한 195M, 같은 초기화 EP1
#
# 지표:
#   BPC/PPL/accuracy, frame-bit/slot accuracy, context gain, prefix/order,
#   semantic continuation margin, greedy/sample 반복, 상태/층 진단, 처리량,
#   peak GPU memory, XNOR-eligible와 실제 packed 실행을 분리 신고한다.
#
# 주장 경계:
#   역전파와 float/STE scaffold를 사용한다. 실제 packed recurrent-core XNOR는
#   실행하지 않으므로 속도/에너지 우위를 주장하지 않는다. temperature/top-k
#   sweep은 생성 진단일 뿐 모델 의미 개선으로 세지 않는다.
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

CODE_VERSION = "GLIM3_21"
LOCAL_ROOT = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
COLAB_CORPUS_PATH = "/content/drive/MyDrive/korean_corpus.txt"
LOCAL_CORPUS_PATH = os.path.join(LOCAL_ROOT, "한국어 데이터", "korean_corpus.txt")
COLAB_CHECKPOINT_PATH = "/content/drive/MyDrive/glim3_20_teacher_packed.pt"
LOCAL_CHECKPOINT_PATH = os.path.join(LOCAL_ROOT, "glim3_20_teacher_packed.pt")
COLAB_RESULTS_PATH = "/content/drive/MyDrive/glim3_21_2k_teacher_packed_results.json"
LOCAL_RESULTS_PATH = os.path.join(LOCAL_ROOT, "glim3_21_2k_teacher_packed_results.json")
COLAB_ADAPTED_CHECKPOINT_PATH = "/content/drive/MyDrive/glim3_21_2k_teacher_packed.pt"
LOCAL_ADAPTED_CHECKPOINT_PATH = os.path.join(LOCAL_ROOT, "glim3_21_2k_teacher_packed.pt")
COLAB_RESUME_CHECKPOINT_PATH = "/content/drive/MyDrive/glim3_21_2k_teacher_packed_resume.pt"
LOCAL_RESUME_CHECKPOINT_PATH = os.path.join(LOCAL_ROOT, "glim3_21_2k_teacher_packed_resume.pt")

CORPUS_PATH = os.environ.get(
    "GLIM_CORPUS_PATH",
    COLAB_CORPUS_PATH if os.path.exists(COLAB_CORPUS_PATH) else LOCAL_CORPUS_PATH,
)
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_21_SOURCE_CHECKPOINT",
    COLAB_CHECKPOINT_PATH
    if os.path.exists(COLAB_CHECKPOINT_PATH)
    else LOCAL_CHECKPOINT_PATH,
)
RESULTS_PATH = os.environ.get(
    "GLIM3_21_RESULTS",
    COLAB_RESULTS_PATH if os.path.isdir("/content/drive/MyDrive") else LOCAL_RESULTS_PATH,
)
ADAPTED_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_21_CHECKPOINT",
    COLAB_ADAPTED_CHECKPOINT_PATH
    if os.path.isdir("/content/drive/MyDrive")
    else LOCAL_ADAPTED_CHECKPOINT_PATH,
)
RESUME_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_21_RESUME_CHECKPOINT",
    COLAB_RESUME_CHECKPOINT_PATH
    if os.path.isdir("/content/drive/MyDrive")
    else LOCAL_RESUME_CHECKPOINT_PATH,
)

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

# Legacy 05 definitions remain below for result-file compatibility, but 09 never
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
VERIFY_VAL_WINDOWS = 256

PHASE_ROTATION = 13
PHASE_LOGIT_SHIFT = 2
PHASE_LOGIT_SCALE = 1.0 / (1 << PHASE_LOGIT_SHIFT)
PHASE_BPC_DELTA_GATE = 0.05
PHASE_REPEAT4_GATE = 0.20
PHASE_CYCLE_GATE = 0.20
PHASE_CROSS6_GATE = 0.15
PHASE_UNIQUE_GATE = 0.30
PHASE_MIN_SWITCH_RATE = 0.05
PHASE_AMP_ADDED_MISMATCH_GATE = 0.01
HISTORICAL_05_REPEAT4 = 0.3454

# GLIM3_10 pre-registered fixed-point error-feedback rule.
DEBT_BITS = 3
DEBT_MAX = (1 << (DEBT_BITS - 1)) - 1
LOGIT_QUANT_BITS = 6
AMBIGUITY_MARGIN_Q = 8  # 8 / 64 = 0.125 logit
DEBT_SCORE_DIVISOR = 256
DEBT_BPC_DELTA_GATE = 0.05
DEBT_REPEAT4_GATE = 0.25
DEBT_CYCLE_GATE = 0.22
DEBT_CROSS6_GATE = 0.20
DEBT_UNIQUE_GATE = 0.28
DEBT_MIN_SWITCH_RATE = 0.05

NOVELTY_TOP_K = 4
NOVELTY_HISTORY = 8
NOVELTY_MARGIN_Q = 16
NOVELTY_ESCAPE_Q = 1
NOVELTY_VAL_WINDOWS = 16
NOVELTY_EVAL_BATCH = 4
NOVELTY_BPC_DELTA_GATE = 0.05
NOVELTY_REPEAT4_GATE = 0.25
NOVELTY_CYCLE_GATE = 0.22
NOVELTY_CROSS6_GATE = 0.20
NOVELTY_UNIQUE_GATE = 0.28
NOVELTY_MIN_SWITCH_RATE = 0.05
NOVELTY_MIN_REPEAT_IMPROVEMENT = 0.05

# GLIM3_14: deterministic top-k mass allocation. Runtime selection uses only
# quantized logits, an integer LUT, additions, comparisons, and a 16-bit rotor.
ROTOR_TOP_K = 40
ROTOR_MASS_BITS = 16
ROTOR_LOGIT_Q = 64
ROTOR_TEMPERATURE_NUM = 17
ROTOR_TEMPERATURE_DEN = 20
ROTOR_MAX_DELTA_Q = 768
ROTOR_PHASE_OFFSETS = (0, 16384, 32768, 49152)
ROTOR_VERIFY_WINDOWS = 32
ROTOR_VERIFY_BATCH = 4
ROTOR_REPEAT4_GATE = 0.10
ROTOR_CYCLE_GATE = 0.15
ROTOR_CROSS6_GATE = 0.15
ROTOR_UNIQUE_GATE = 0.40
ROTOR_MIN_SWITCH_RATE = 0.20

ADAPT_STEPS = 100
ADAPT_TEACHER_BATCH = 64
ADAPT_TEACHER_SEQ = 128
ADAPT_ROLLOUT_BATCH = 8
ADAPT_ROLLOUT_WARM = 16
ADAPT_ROLLOUT_HORIZON = 6
ADAPT_ROLLOUT_WEIGHT = 0.25
ADAPT_LR = 1.0e-4
ADAPT_WEIGHT_DECAY = 0.0
ADAPT_BPC_DELTA_GATE = 0.10
ADAPT_GREEDY_REPEAT_GATE = 0.25
ADAPT_GREEDY_CYCLE_GATE = 0.25
ADAPT_GREEDY_CROSS6_GATE = 0.20
ADAPT_GREEDY_UNIQUE_GATE = 0.25

CONTINUE_STEPS = 2_000
CONTINUE_GENERATION_STEPS = (500, 1_000, 1_500, 2_000)
CONTINUE_START_LR = 8.0e-5
CONTINUE_END_LR = 1.0e-5
CONTINUE_BPC_GATE = 3.9698  # GLIM2-1K + 0.05
CONTINUE_BPC_GAIN_GATE = 0.15
CONTINUE_PARTIAL_BPC_GATE = 4.05
CONTINUE_PARTIAL_GAIN_GATE = 0.10
CONTINUE_REPEAT4_GATE = 0.10
CONTINUE_CYCLE_GATE = 0.20
CONTINUE_CROSS6_GATE = 0.10
CONTINUE_UNIQUE_GATE = 0.30
PACKED_WORD_COEFFICIENTS = np.asarray([1, 2, 4, 8, 16, -32], dtype=np.int64)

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


class GLIMBinaryPhaseArbiter(nn.Module):
    """A parameter-free 58-bit rolling phase used inside frame competition."""

    def __init__(self, frame_table):
        super().__init__()
        if frame_table.size(-1) != TOTAL_BITS:
            raise ValueError("phase arbiter requires exact GLIM frames")
        if math.gcd(PHASE_ROTATION, TOTAL_BITS) != 1:
            raise ValueError("phase rotation must be coprime with the frame width")
        frame_sign = frame_table.detach().float().mul(2).sub(1)
        self.register_buffer("frame_sign", frame_sign, persistent=False)

    def initial(self, batch_size, device):
        return torch.zeros(batch_size, TOTAL_BITS, dtype=torch.bool, device=device)

    def update(self, phase, frames01):
        frames = frames01
        if frames.ndim == 3:
            if frames.size(1) != 1:
                raise ValueError("phase step accepts one frame per batch")
            frames = frames[:, 0]
        if frames.ndim != 2 or frames.size(-1) != TOTAL_BITS:
            raise ValueError("phase update expects [B,58] frames")
        frame_bits = frames > 0.5
        if phase is None:
            phase = self.initial(frame_bits.size(0), frame_bits.device)
        if phase.shape != frame_bits.shape:
            raise ValueError("phase and frame shapes differ")
        return torch.logical_xor(
            torch.roll(phase, shifts=PHASE_ROTATION, dims=-1),
            frame_bits,
        )

    def sequence(self, frames01):
        if frames01.ndim != 3 or frames01.size(-1) != TOTAL_BITS:
            raise ValueError("phase sequence expects [B,T,58] frames")
        phase = None
        outputs = torch.empty_like(frames01, dtype=torch.bool)
        for position in range(frames01.size(1)):
            phase = self.update(phase, frames01[:, position])
            outputs[:, position] = phase
        return outputs

    def forward(self, base_logits, phase):
        if phase.shape[:-1] != base_logits.shape[:-1]:
            raise ValueError("phase and logits prefixes differ")
        context = (
            torch.amp.autocast(device_type="cuda", enabled=False)
            if base_logits.device.type == "cuda"
            else nullcontext()
        )
        with context:
            phase_sign = phase.float().mul(2).sub(1)
            flat_phase = phase_sign.reshape(-1, TOTAL_BITS)
            correlation = torch.matmul(
                flat_phase,
                self.frame_sign.float().transpose(0, 1),
            )
            correlation = correlation / power_of_two_divisor(TOTAL_BITS)
            phase_logits = correlation.reshape(base_logits.shape)
        return base_logits.float() + PHASE_LOGIT_SCALE * phase_logits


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
        self.phase_arbiter = GLIMBinaryPhaseArbiter(frame_table)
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

    def step_frame_phase(self, frames01, recurrent_state=None):
        if recurrent_state is None:
            layer_state = None
            phase = None
        else:
            if not isinstance(recurrent_state, tuple) or len(recurrent_state) != 2:
                raise ValueError("phase recurrent state must be (layers, phase)")
            layer_state, phase = recurrent_state
        base_logits, next_layers, state = self.step_frame(frames01, layer_state)
        next_phase = self.phase_arbiter.update(phase, frames01)
        phase_logits = self.phase_arbiter(base_logits, next_phase)
        return phase_logits, (next_layers, next_phase), state, base_logits

    def step_token_phase(self, token_ids, recurrent_state=None):
        return self.step_frame_phase(self.frame_table[token_ids], recurrent_state)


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


def evaluate_phase_pair(model, starts, ids_array, sample_windows, seed):
    """Paired teacher-forced BPC for untouched and phase-arbitrated logits."""
    rng = np.random.default_rng(seed)
    sample_count = min(sample_windows, len(starts))
    selected = rng.choice(len(starts), size=sample_count, replace=False)
    selected_starts = starts[selected]

    base_ce_sum = 0.0
    phase_ce_sum = 0.0
    token_count = 0
    switched = 0
    delta_sum = 0.0
    delta_count = 0
    phase_positive = 0
    phase_total = 0

    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(selected_starts), EVAL_BATCH_SIZE):
            x, y = pack_batch(
                selected_starts[offset : offset + EVAL_BATCH_SIZE],
                ids_array,
            )
            with autocast_ctx():
                base_logits = model(x)
            phase = model.phase_arbiter.sequence(model.frame_table[x])
            phase_logits = model.phase_arbiter(base_logits, phase)

            base_ce_sum += raw_cross_entropy(
                base_logits, y, reduction="sum"
            ).item()
            phase_ce_sum += raw_cross_entropy(
                phase_logits, y, reduction="sum"
            ).item()
            token_count += y.numel()
            switched += (
                base_logits.argmax(dim=-1) != phase_logits.argmax(dim=-1)
            ).sum().item()
            delta_sum += (phase_logits - base_logits.float()).abs().sum().item()
            delta_count += phase_logits.numel()
            phase_positive += phase.sum().item()
            phase_total += phase.numel()

    base_ce = base_ce_sum / max(token_count, 1)
    phase_ce = phase_ce_sum / max(token_count, 1)
    return {
        "windows": int(sample_count),
        "tokens": int(token_count),
        "baseline_bpc": float(base_ce / math.log(2)),
        "phase_bpc": float(phase_ce / math.log(2)),
        "phase_bpc_delta": float((phase_ce - base_ce) / math.log(2)),
        "teacher_top1_switch_rate": float(switched / max(token_count, 1)),
        "mean_absolute_logit_delta": float(delta_sum / max(delta_count, 1)),
        "phase_positive_rate": float(phase_positive / max(phase_total, 1)),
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
        phase_recurrent = None
        phase_step_logits = []
        for token_index in range(ids.size(1)):
            logits, recurrent, state = model.step_token(ids[:, token_index], recurrent)
            step_logits.append(logits)
            step_states.append(state)
            phase_logits, phase_recurrent, _, _ = model.step_token_phase(
                ids[:, token_index], phase_recurrent
            )
            phase_step_logits.append(phase_logits)
        logits_step = torch.stack(step_logits, dim=1)
        states_step = torch.stack(step_states, dim=1)
        phase_logits_step = torch.stack(phase_step_logits, dim=1)
        phase_full = model.phase_arbiter.sequence(model.frame_table[ids])
        phase_logits_full = model.phase_arbiter(logits_full, phase_full)
        prototypes = model.prototypes()
        input_words = model.encode_ids(torch.arange(vocab_size, device=ids.device))
        row_ids = torch.tensor(
            [0, max(vocab_size // 2, 1), vocab_size - 1], device=ids.device
        )
        row_logits = torch.full(
            (row_ids.numel(), vocab_size), -100.0, device=ids.device
        )
        row_logits[torch.arange(row_ids.numel(), device=ids.device), row_ids] = 100.0
        emitted_frames = model.logits_to_frames(row_logits)

    if not torch.equal(states_full, states_frames) or not torch.equal(
        logits_full, logits_frames
    ):
        raise AssertionError("token transport adapter changed direct GLIM-frame semantics")
    if not torch.equal(model.output_register.frame_addresses, model.frame_table):
        raise AssertionError("associative output rows lost their GLIM-frame addresses")
    if not torch.equal(emitted_frames, model.frame_table[row_ids]):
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
    phase_logit_error = (
        phase_logits_full.float() - phase_logits_step.float()
    ).abs().max().item()
    phase_state_error = (
        phase_full[:, -1] != phase_recurrent[1]
    ).float().max().item()
    tolerance = 1e-5
    print(
        f"[VERIFY] state_err={state_error:.2e} logit_err={logit_error:.2e} "
        f"phase_logit_err={phase_logit_error:.2e} "
        f"levels={torch.unique(torch.round(prototypes * scale)).numel()} "
        f"tolerance={tolerance:.1e}"
    )
    if phase_state_error != 0:
        raise AssertionError("full and step phase registers disagree")
    if (
        state_error > tolerance
        or logit_error > tolerance
        or phase_logit_error > tolerance
    ):
        raise AssertionError("full forward and recurrent step disagree")

    if USE_AMP:
        with torch.inference_mode():
            with autocast_ctx():
                amp_base_full = model(ids)
            amp_phase_full = model.phase_arbiter(amp_base_full, phase_full)
            amp_recurrent = None
            amp_base_steps = []
            amp_steps = []
            for token_index in range(ids.size(1)):
                with autocast_ctx():
                    amp_logits, amp_recurrent, _, amp_base_logits = model.step_token_phase(
                        ids[:, token_index], amp_recurrent
                    )
                amp_steps.append(amp_logits)
                amp_base_steps.append(amp_base_logits)
            amp_phase_step = torch.stack(amp_steps, dim=1)
            amp_base_step = torch.stack(amp_base_steps, dim=1)
        valid_base_full = amp_base_full[..., 1:]
        valid_base_step = amp_base_step[..., 1:]
        valid_full = amp_phase_full[..., 1:]
        valid_step = amp_phase_step[..., 1:]
        amp_error = (valid_full - valid_step).abs().max().item()
        amp_base_mismatch = (
            valid_base_full.argmax(dim=-1) != valid_base_step.argmax(dim=-1)
        ).float().mean().item()
        amp_mismatch = (
            valid_full.argmax(dim=-1) != valid_step.argmax(dim=-1)
        ).float().mean().item()
        print(
            f"[VERIFY-PHASE-AMP-SYNTHETIC] valid-logit-error={amp_error:.2e} "
            f"baseline-mismatch={amp_base_mismatch:.3e} "
            f"phase-mismatch={amp_mismatch:.3e}"
        )


def verify_phase_checkpoint_boundary(model, data):
    """Compare AMP full/step decisions on real validation text, not random tokens."""
    starts = data.val_starts[:2]
    if len(starts) < 2:
        raise AssertionError("real-checkpoint AMP verification needs two windows")
    x, _ = pack_batch(starts, data.val_ids)
    model.eval()
    with torch.inference_mode():
        with autocast_ctx():
            base_full = model(x)
        phase_full_state = model.phase_arbiter.sequence(model.frame_table[x])
        phase_full = model.phase_arbiter(base_full, phase_full_state)

        recurrent = None
        base_steps = []
        phase_steps = []
        for position in range(x.size(1)):
            with autocast_ctx():
                phase_logits, recurrent, _, base_logits = model.step_token_phase(
                    x[:, position], recurrent
                )
            base_steps.append(base_logits)
            phase_steps.append(phase_logits)
        base_step = torch.stack(base_steps, dim=1)
        phase_step = torch.stack(phase_steps, dim=1)

    base_valid_full = base_full[..., 1:]
    base_valid_step = base_step[..., 1:]
    phase_valid_full = phase_full[..., 1:]
    phase_valid_step = phase_step[..., 1:]
    base_mismatch = (
        base_valid_full.argmax(dim=-1) != base_valid_step.argmax(dim=-1)
    ).float().mean().item()
    phase_mismatch = (
        phase_valid_full.argmax(dim=-1) != phase_valid_step.argmax(dim=-1)
    ).float().mean().item()
    phase_error = (phase_valid_full - phase_valid_step).abs().max().item()
    phase_delta_full = phase_valid_full - base_valid_full.float()
    phase_delta_step = phase_valid_step - base_valid_step.float()
    phase_delta_error = (phase_delta_full - phase_delta_step).abs().max().item()
    added_mismatch = phase_mismatch - base_mismatch
    numerical_boundary_pass = (
        added_mismatch <= PHASE_AMP_ADDED_MISMATCH_GATE
    )
    print(
        f"[VERIFY-PHASE-AMP-REAL] valid-logit-error={phase_error:.2e} "
        f"phase-delta-error={phase_delta_error:.2e} "
        f"baseline-mismatch={base_mismatch:.4f} "
        f"phase-mismatch={phase_mismatch:.4f} added={added_mismatch:+.4f} "
        f"boundary-pass={numerical_boundary_pass}"
    )
    if phase_delta_error > 1e-5:
        raise AssertionError("phase delta itself differs between full and step paths")
    return {
        "valid_logit_error": float(phase_error),
        "phase_delta_error": float(phase_delta_error),
        "baseline_argmax_mismatch": float(base_mismatch),
        "phase_argmax_mismatch": float(phase_mismatch),
        "added_argmax_mismatch": float(added_mismatch),
        "added_argmax_mismatch_gate": PHASE_AMP_ADDED_MISMATCH_GATE,
        "pass": bool(numerical_boundary_pass),
    }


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
    phase_cache_bits = TOTAL_BITS
    phase_xnor_ops = (vocab_size - 1) * TOTAL_BITS
    total_cache_bits = context_cache_bits + phase_cache_bits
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
        "baseline_xnor_eligible_ops_per_token": int(xnor_ops_per_token),
        "phase_xnor_eligible_ops_per_token": int(phase_xnor_ops),
        "xnor_eligible_ops_per_token": int(xnor_ops_per_token + phase_xnor_ops),
        "actual_packed_xnor_ops_per_token": 0,
        "binary_counter_updates_per_token": int(counter_ops),
        "phase_boolean_ops_per_token": int(TOTAL_BITS),
        "phase_parameters": 0,
        "phase_cache_bits": int(phase_cache_bits),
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
        "total_cache_bits": int(total_cache_bits),
        "total_cache_bytes": int(math.ceil(total_cache_bits / 8)),
        "transformer_kv_cache_bytes": 0,
        "binary_trace_cache_bytes": int(math.ceil(total_cache_bits / 8)),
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
# Frozen GLIM3_05 checkpoint support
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
            "09 must start from the exact GLIM3_05 language anchor checkpoint"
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
    phase_enabled=False,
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
    phase_signatures = []
    base_phase_switches = []

    with torch.inference_mode():
        for token_id in prompt_ids:
            token = torch.tensor([token_id], device=DEVICE)
            with autocast_ctx():
                if phase_enabled:
                    core_logits, recurrent, state, base_logits = (
                        model.step_token_phase(token, recurrent)
                    )
                else:
                    core_logits, recurrent, state = model.step_token(token, recurrent)
                    base_logits = core_logits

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
            base_argmax = int(base_logits[..., 1:].argmax(dim=-1).item()) + 1
            probe_argmax = int(probe_logits[..., 1:].argmax(dim=-1).item()) + 1
            argmax_agreements.append(float(glim_argmax == probe_argmax))
            base_phase_switches.append(float(glim_argmax != base_argmax))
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
            if phase_enabled:
                phase_signatures.append(
                    np.packbits(recurrent[1].detach().cpu().numpy()[0]).tobytes()
                )

            token = torch.tensor([next_id], device=DEVICE)
            with autocast_ctx():
                if phase_enabled:
                    core_logits, recurrent, state, base_logits = (
                        model.step_token_phase(token, recurrent)
                    )
                else:
                    core_logits, recurrent, state = model.step_token(token, recurrent)
                    base_logits = core_logits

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
        "phase_unique_ratio": (
            len(set(phase_signatures)) / len(phase_signatures)
            if phase_signatures else 0.0
        ),
        "base_phase_top1_switch_rate": _mean_or_zero(base_phase_switches),
    }
    return {
        "prompt": prompt,
        "driver_head": driver_head,
        "decode_mode": decode_mode,
        "seed": int(seed),
        "phase_enabled": bool(phase_enabled),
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
                if run["phase_enabled"]:
                    core_logits, recurrent, state, _ = model.step_token_phase(
                        token, recurrent
                    )
                else:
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
                if run["phase_enabled"]:
                    core_logits, recurrent, state, _ = model.step_token_phase(
                        token, recurrent
                    )
                else:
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


def run_phase_arbiter(data):
    model, probe, source_result = load_frozen_source(data)
    parameter_digest_before = _module_digest(model, probe)
    verify_binary_invariants(model, len(data.char2idx))
    amp_boundary = verify_phase_checkpoint_boundary(model, data)
    paired_eval = evaluate_phase_pair(
        model,
        data.val_starts,
        data.val_ids,
        VERIFY_VAL_WINDOWS,
        SEED + 19000,
    )
    efficiency = efficiency_summary(model, probe, len(data.char2idx))
    print(
        f"[09-BPC] windows={VERIFY_VAL_WINDOWS} "
        f"baseline={paired_eval['baseline_bpc']:.4f} "
        f"phase={paired_eval['phase_bpc']:.4f} "
        f"delta={paired_eval['phase_bpc_delta']:+.4f} "
        f"teacher-switch={paired_eval['teacher_top1_switch_rate']:.3f}"
    )
    print(
        f"[09-MEMORY] phase-cache={efficiency['phase_cache_bits']} bits "
        f"phase-XNOR={efficiency['phase_xnor_eligible_ops_per_token']:,}/tok | "
        "VxV=0 training-graph=0 backward=0 optimizer=0"
    )

    arms = {"baseline": False, "phase": True}
    arm_runs = {name: [] for name in arms}
    for arm_name, phase_enabled in arms.items():
        for prompt in PROMPTS:
            run = run_closed_loop(
                model,
                probe,
                prompt,
                data.char2idx,
                data.idx2char,
                "glim",
                "greedy",
                GEN_SEED,
                phase_enabled=phase_enabled,
            )
            if prompt == PROMPTS[0]:
                verify_replay_equivalence(model, probe, run, data.char2idx)
            if not phase_enabled:
                expected = (
                    source_result.get("generations", {})
                    .get(prompt, {})
                    .get("glim", {})
                    .get("greedy")
                )
                if expected is not None and run["text"] != expected:
                    raise AssertionError("baseline no longer replays GLIM3_05 exactly")
            arm_runs[arm_name].append(run)
            print(f"[09-GEN/{arm_name}/greedy] {run['text']}")

    summaries = {
        arm_name: summarize_arm(runs) for arm_name, runs in arm_runs.items()
    }
    baseline = summaries["baseline"]
    phase = summaries["phase"]

    def mean(summary, section, key):
        return summary[section][key]["mean"]

    baseline_repeat = mean(baseline, "text", "repeat4")
    phase_repeat = mean(phase, "text", "repeat4")
    phase_cycle = mean(phase, "text", "suffix_cycle_ratio")
    phase_unique = mean(phase, "text", "unique_char_ratio")
    phase_cross6 = phase["pairwise_6gram_jaccard"]["mean"]
    phase_switch = mean(phase, "state", "base_phase_top1_switch_rate")
    phase_state_unique = mean(phase, "state", "phase_unique_ratio")

    if abs(baseline_repeat - HISTORICAL_05_REPEAT4) > 0.02:
        raise AssertionError("baseline repeat metric does not reproduce GLIM3_05")
    quality_pass = paired_eval["phase_bpc_delta"] <= PHASE_BPC_DELTA_GATE
    switch_pass = phase_switch >= PHASE_MIN_SWITCH_RATE
    numerical_pass = amp_boundary["pass"]
    repetition_pass = (
        phase_repeat <= PHASE_REPEAT4_GATE
        and phase_cycle <= PHASE_CYCLE_GATE
        and phase_cross6 <= PHASE_CROSS6_GATE
        and phase_unique >= PHASE_UNIQUE_GATE
    )

    if quality_pass and switch_pass and repetition_pass and numerical_pass:
        verdict = "BINARY_PHASE_ARBITER_PASS"
        next_step = "lock this selector and test long-horizon training stability"
    elif quality_pass and switch_pass and repetition_pass and not numerical_pass:
        verdict = "BINARY_PHASE_ARBITER_NUMERICAL_BOUNDARY_FAIL"
        next_step = "reject this implementation boundary; the formula is AMP-sensitive"
    elif repetition_pass and not quality_pass:
        verdict = "BINARY_PHASE_ARBITER_BPC_TRADEOFF_FAIL"
        next_step = "reject this formula; diversity was purchased with teacher-forced quality"
    elif not switch_pass:
        verdict = "BINARY_PHASE_ARBITER_INERT"
        next_step = "reject this formula; its phase did not alter enough deterministic winners"
    else:
        verdict = "BINARY_PHASE_ARBITER_REJECT"
        next_step = "return to GLIM3_05; do not tune this rolling-phase amplitude"

    parameter_digest_after = _module_digest(model, probe)
    if parameter_digest_after != parameter_digest_before:
        raise AssertionError("frozen phase experiment mutated model parameters")

    source_validation = source_result["validation"]
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Can a parameter-free rolling GLIM-frame phase break deterministic "
            "phrase orbits without damaging the frozen GLIM3_05 distribution?"
        ),
        "formula": {
            "phase_update": "P_t = ROTL(P_{t-1},13) XOR F_t",
            "score": "L'_t(y) = L_t(y) + bipolar_dot(P_t,F_y)/(8*4)",
        },
        "source": {
            "checkpoint": SOURCE_CHECKPOINT_PATH,
            "code_version": source_result["code_version"],
            "glim_bpc": float(source_validation["glim_bpc"]),
            "probe_bpc": float(source_validation["probe_bpc"]),
        },
        "pre_registered_lines": {
            "phase_bpc_delta": PHASE_BPC_DELTA_GATE,
            "repeat4": PHASE_REPEAT4_GATE,
            "suffix_cycle": PHASE_CYCLE_GATE,
            "cross_prompt_6gram": PHASE_CROSS6_GATE,
            "unique_char": PHASE_UNIQUE_GATE,
            "minimum_top1_switch_rate": PHASE_MIN_SWITCH_RATE,
            "maximum_added_amp_argmax_mismatch": PHASE_AMP_ADDED_MISMATCH_GATE,
        },
        "paired_teacher_forced": paired_eval,
        "real_checkpoint_amp_boundary": amp_boundary,
        "arms": summaries,
        "effects": {
            "repeat4_delta": float(phase_repeat - baseline_repeat),
            "top1_switch_rate": float(phase_switch),
            "phase_state_unique_ratio": float(phase_state_unique),
        },
        "gates": {
            "quality": quality_pass,
            "winner_switch": switch_pass,
            "repetition": repetition_pass,
            "numerical_boundary": numerical_pass,
        },
        "efficiency": efficiency,
        "verdict": verdict,
        "next": next_step,
        "invariants": {
            "parameter_digest_unchanged": True,
            "strict_checkpoint_load": True,
            "vocabulary_match": True,
            "baseline_replay_exact": True,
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
    print("GLIM3 09 - GLIM BINARY PHASE ARBITER VERDICT")
    print("=" * 118)
    print(
        f"BPC baseline={paired_eval['baseline_bpc']:.4f} "
        f"phase={paired_eval['phase_bpc']:.4f} "
        f"delta={paired_eval['phase_bpc_delta']:+.4f}"
    )
    print(
        f"repeat4 {baseline_repeat:.4f}->{phase_repeat:.4f} | "
        f"cycle={phase_cycle:.4f} cross6={phase_cross6:.4f} "
        f"unique={phase_unique:.4f}"
    )
    print(
        f"top1-switch={phase_switch:.3f} | phase-state-unique={phase_state_unique:.3f} | "
        f"phase-cache={efficiency['phase_cache_bits']} bits | "
        f"additional-XNOR={efficiency['phase_xnor_eligible_ops_per_token']:,}/tok"
    )
    print(
        f"AMP added argmax mismatch={amp_boundary['added_argmax_mismatch']:+.4f} "
        f"<= {PHASE_AMP_ADDED_MISMATCH_GATE:.4f} "
        f"({numerical_pass})"
    )
    print(
        "training=0 | backward=0 | optimizer=0 | parameter-change=0 | "
        "packed-XNOR executed=0"
    )
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


class GLIMBinaryErrorFeedbackArbiter(nn.Module):
    """Parameter-free signed 3-bit debt over the exact 58-bit GLIM frame."""

    def __init__(self, frame_table):
        super().__init__()
        if frame_table.ndim != 2 or frame_table.size(-1) != TOTAL_BITS:
            raise ValueError("error-feedback arbiter requires [V,58] GLIM frames")
        frame_sign = frame_table.detach().to(torch.int8).mul(2).sub(1)
        self.register_buffer("frame_sign", frame_sign, persistent=False)

    def initial(self, batch_size, device):
        return torch.zeros(
            batch_size, TOTAL_BITS, dtype=torch.int8, device=device
        )

    def apply(self, base_logits, debt):
        if debt is None:
            debt = self.initial(base_logits.shape[0], base_logits.device)
        if debt.shape != (*base_logits.shape[:-1], TOTAL_BITS):
            raise ValueError("debt and logits prefixes differ")
        context = (
            torch.amp.autocast(device_type="cuda", enabled=False)
            if base_logits.device.type == "cuda"
            else nullcontext()
        )
        with context:
            flat_debt = debt.reshape(-1, TOTAL_BITS).float()
            # Every product and sum is an exact small integer in FP32. The
            # implementation is scaffolding for three signed bit-plane XNOR sums.
            correlation = torch.matmul(
                flat_debt,
                self.frame_sign.float().transpose(0, 1),
            ).reshape(base_logits.shape)
            correction = correlation / DEBT_SCORE_DIVISOR
        return base_logits.float() + correction

    def update(self, base_logits, selected_ids, debt):
        if base_logits.ndim != 2:
            raise ValueError("debt update expects [B,V] logits")
        if selected_ids.ndim != 1 or selected_ids.size(0) != base_logits.size(0):
            raise ValueError("selected ids must be [B]")
        if debt is None:
            debt = self.initial(base_logits.size(0), base_logits.device)

        quantized = torch.round(
            base_logits.float()[..., 1:] * (1 << LOGIT_QUANT_BITS)
        ).to(torch.int32)
        top_values, top_indices = quantized.topk(k=2, dim=-1)
        first_ids = top_indices[:, 0] + 1
        second_ids = top_indices[:, 1] + 1
        margin_q = top_values[:, 0] - top_values[:, 1]
        ambiguous = margin_q <= AMBIGUITY_MARGIN_Q

        selected_sign = self.frame_sign[selected_ids].to(torch.int16)
        alternative_ids = torch.where(
            selected_ids == first_ids,
            second_ids,
            first_ids,
        )
        alternative_sign = self.frame_sign[alternative_ids].to(torch.int16)
        debt16 = debt.to(torch.int16)

        debt_sign = torch.sign(debt16)
        repay = (debt_sign != 0) & (debt_sign == selected_sign)
        repaid = debt16 - debt_sign * repay.to(torch.int16)

        differing = selected_sign != alternative_sign
        deposit = alternative_sign * differing.to(torch.int16)
        deposit = deposit * ambiguous.unsqueeze(-1).to(torch.int16)
        next_debt = torch.clamp(
            repaid + deposit, -DEBT_MAX, DEBT_MAX
        ).to(torch.int8)

        diagnostics = {
            "ambiguous_rate": ambiguous.float().mean().item(),
            "mean_margin_q": margin_q.float().mean().item(),
            "deposit_rate": (deposit != 0).float().mean().item(),
            "repay_rate": repay.float().mean().item(),
            "nonzero_rate": (next_debt != 0).float().mean().item(),
            "saturation_rate": (
                next_debt.abs() == DEBT_MAX
            ).float().mean().item(),
            "mean_abs_debt": next_debt.float().abs().mean().item(),
        }
        return next_debt, diagnostics


def verify_error_feedback_operator(frame_table):
    arbiter = GLIMBinaryErrorFeedbackArbiter(frame_table).to(DEVICE)
    debt = arbiter.initial(2, DEVICE)
    logits = torch.full(
        (2, frame_table.size(0)), -4.0, dtype=torch.float32, device=DEVICE
    )
    logits[:, 0] = -1e4
    logits[0, 1] = 2.0
    logits[0, 2] = 1.95
    logits[1, 2] = 2.0
    logits[1, 1] = 1.95
    unchanged = arbiter.apply(logits, debt)
    if not torch.equal(unchanged, logits):
        raise AssertionError("zero debt changed logits")
    selected = torch.tensor([1, 2], device=DEVICE)
    next_debt, diagnostics = arbiter.update(logits, selected, debt)
    if next_debt.dtype != torch.int8:
        raise AssertionError("debt is not stored as int8 fixed state")
    if next_debt.abs().max().item() > DEBT_MAX:
        raise AssertionError("debt escaped the registered 3-bit range")
    if diagnostics["nonzero_rate"] <= 0:
        raise AssertionError("ambiguous alternatives did not create debt")
    adjusted_a = arbiter.apply(logits, next_debt)
    adjusted_b = arbiter.apply(logits, next_debt.clone())
    if not torch.equal(adjusted_a, adjusted_b):
        raise AssertionError("error-feedback scoring is not deterministic")
    print("[VERIFY-10-OPERATOR] zero, bounded debt, and exact replay passed")


def evaluate_error_feedback_pair(model, arbiter, starts, ids_array, sample_windows, seed):
    rng = np.random.default_rng(seed)
    sample_count = min(sample_windows, len(starts))
    selected = rng.choice(len(starts), size=sample_count, replace=False)
    selected_starts = starts[selected]
    base_ce_sum = 0.0
    debt_ce_sum = 0.0
    token_count = 0
    switched = 0
    diagnostic_sums = {
        "ambiguous_rate": 0.0,
        "deposit_rate": 0.0,
        "repay_rate": 0.0,
        "nonzero_rate": 0.0,
        "saturation_rate": 0.0,
        "mean_abs_debt": 0.0,
    }
    diagnostic_weight = 0

    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(selected_starts), EVAL_BATCH_SIZE):
            x, y = pack_batch(
                selected_starts[offset : offset + EVAL_BATCH_SIZE], ids_array
            )
            with autocast_ctx():
                base_logits = model(x)
            debt = arbiter.initial(x.size(0), x.device)
            adjusted_steps = []
            for position in range(x.size(1)):
                current_base = base_logits[:, position]
                adjusted = arbiter.apply(current_base, debt)
                adjusted_steps.append(adjusted)
                debt, diagnostics = arbiter.update(
                    current_base, y[:, position], debt
                )
                weight = x.size(0)
                diagnostic_weight += weight
                for key in diagnostic_sums:
                    diagnostic_sums[key] += diagnostics[key] * weight
            adjusted_logits = torch.stack(adjusted_steps, dim=1)
            base_ce_sum += raw_cross_entropy(
                base_logits.float(), y, reduction="sum"
            ).item()
            debt_ce_sum += raw_cross_entropy(
                adjusted_logits, y, reduction="sum"
            ).item()
            token_count += y.numel()
            switched += (
                base_logits.float().argmax(dim=-1)
                != adjusted_logits.argmax(dim=-1)
            ).sum().item()

    base_ce = base_ce_sum / max(token_count, 1)
    debt_ce = debt_ce_sum / max(token_count, 1)
    return {
        "windows": int(sample_count),
        "tokens": int(token_count),
        "baseline_bpc": float(base_ce / math.log(2)),
        "debt_bpc": float(debt_ce / math.log(2)),
        "debt_bpc_delta": float((debt_ce - base_ce) / math.log(2)),
        "teacher_top1_switch_rate": float(switched / max(token_count, 1)),
        "diagnostics": {
            key: float(value / max(diagnostic_weight, 1))
            for key, value in diagnostic_sums.items()
        },
    }


def run_closed_loop_debt(
    model,
    probe,
    arbiter,
    prompt,
    char2idx,
    idx2char,
    seed,
    debt_enabled,
):
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)
    prompt_ids = [char2idx.get(char, 0) for char in prompt]
    if not prompt_ids or 0 in prompt_ids:
        raise AssertionError(f"diagnostic prompt contains checkpoint OOV: {prompt!r}")

    recurrent = None
    debt = arbiter.initial(1, DEVICE)
    base_logits = None
    adjusted_logits = None
    debt_diagnostics = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            if base_logits is not None and debt_enabled:
                observed = torch.tensor([token_id], device=DEVICE)
                debt, diagnostics = arbiter.update(base_logits, observed, debt)
                debt_diagnostics.append(diagnostics)
            token = torch.tensor([token_id], device=DEVICE)
            with autocast_ctx():
                base_logits, recurrent, state = model.step_token(token, recurrent)
            adjusted_logits = (
                arbiter.apply(base_logits, debt)
                if debt_enabled
                else base_logits.float()
            )

        generated_ids = []
        generated_chars = []
        state_signatures = []
        coarse_signatures = []
        debt_signatures = []
        state_features = []
        state_flips = []
        switches = []
        step_digests = []
        previous_sign = None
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
        agreements = []

        for _ in range(GEN_MAX_NEW_TOKENS):
            with autocast_ctx():
                probe_logits = probe(state)
            for key, value in _distribution_stats(adjusted_logits).items():
                scorer_series["glim"][key].append(value)
            for key, value in _distribution_stats(probe_logits).items():
                scorer_series["probe"][key].append(value)

            next_id = _prediction_token(adjusted_logits, "greedy", generator)
            generated_ids.append(next_id)
            generated_chars.append(idx2char.get(next_id, ""))
            scorer_series["glim"]["chosen_nll"].append(
                _chosen_nll(adjusted_logits, next_id)
            )
            scorer_series["probe"]["chosen_nll"].append(
                _chosen_nll(probe_logits, next_id)
            )
            base_top1 = int(base_logits[..., 1:].argmax(dim=-1).item()) + 1
            debt_top1 = int(adjusted_logits[..., 1:].argmax(dim=-1).item()) + 1
            probe_top1 = int(probe_logits[..., 1:].argmax(dim=-1).item()) + 1
            switches.append(float(base_top1 != debt_top1))
            agreements.append(float(debt_top1 == probe_top1))

            words, coarse, fixed_signature, coarse_signature = _state_codes(state)
            state_signatures.append(fixed_signature)
            coarse_signatures.append(coarse_signature)
            state_features.append(coarse)
            current_sign = words >= 0
            if previous_sign is not None:
                state_flips.append(float(np.mean(current_sign != previous_sign)))
            previous_sign = current_sign
            debt_signatures.append(debt.detach().cpu().numpy()[0].tobytes())
            step_digests.append(_step_digest(words, adjusted_logits, probe_logits))

            selected = torch.tensor([next_id], device=DEVICE)
            if debt_enabled:
                debt, diagnostics = arbiter.update(base_logits, selected, debt)
                debt_diagnostics.append(diagnostics)
            token = selected
            with autocast_ctx():
                base_logits, recurrent, state = model.step_token(token, recurrent)
            adjusted_logits = (
                arbiter.apply(base_logits, debt)
                if debt_enabled
                else base_logits.float()
            )

    continuation = "".join(generated_chars)
    debt_means = {
        key: _mean_or_zero([item[key] for item in debt_diagnostics])
        for key in (
            "ambiguous_rate",
            "deposit_rate",
            "repay_rate",
            "nonzero_rate",
            "saturation_rate",
            "mean_abs_debt",
        )
    }
    scorer_summary = {
        head: {key: _mean_or_zero(values) for key, values in series.items()}
        for head, series in scorer_series.items()
    }
    state_summary = {
        "fixed_word_unique_ratio": len(set(state_signatures)) / len(state_signatures),
        "coarse_sign_unique_ratio": len(set(coarse_signatures)) / len(coarse_signatures),
        "adjacent_sign_flip_rate": _mean_or_zero(state_flips),
        "positive_rate": 0.0,
        "coarse_effective_rank": _effective_rank(state_features),
        "debt_unique_ratio": len(set(debt_signatures)) / len(debt_signatures),
        "base_debt_top1_switch_rate": _mean_or_zero(switches),
        **debt_means,
    }
    return {
        "prompt": prompt,
        "driver_head": "glim",
        "decode_mode": "greedy",
        "seed": int(seed),
        "debt_enabled": bool(debt_enabled),
        "continuation": continuation,
        "text": prompt + continuation,
        "text_metrics": _trajectory_text_metrics(continuation, generated_ids),
        "state_metrics": state_summary,
        "scorers": scorer_summary,
        "head_argmax_agreement": _mean_or_zero(agreements),
        "_generated_ids": generated_ids,
        "_step_digests": step_digests,
    }


def verify_debt_replay(model, probe, arbiter, run, char2idx, idx2char):
    replay = run_closed_loop_debt(
        model,
        probe,
        arbiter,
        run["prompt"],
        char2idx,
        idx2char,
        run["seed"],
        run["debt_enabled"],
    )
    if replay["_generated_ids"] != run["_generated_ids"]:
        raise AssertionError("error-feedback online replay changed generated ids")
    if replay["_step_digests"] != run["_step_digests"]:
        raise AssertionError("error-feedback online replay changed state/logit digest")


def run_error_feedback_arbiter(data):
    model, probe, source_result = load_frozen_source(data)
    arbiter = GLIMBinaryErrorFeedbackArbiter(data.frame_table.to(DEVICE)).to(DEVICE)
    parameter_digest_before = _module_digest(model, probe)
    verify_error_feedback_operator(data.frame_table.to(DEVICE))
    paired_eval = evaluate_error_feedback_pair(
        model,
        arbiter,
        data.val_starts,
        data.val_ids,
        VERIFY_VAL_WINDOWS,
        SEED + 20000,
    )
    print(
        f"[10-BPC] windows={VERIFY_VAL_WINDOWS} "
        f"baseline={paired_eval['baseline_bpc']:.4f} "
        f"debt={paired_eval['debt_bpc']:.4f} "
        f"delta={paired_eval['debt_bpc_delta']:+.4f} "
        f"teacher-switch={paired_eval['teacher_top1_switch_rate']:.3f}"
    )

    arm_runs = {"baseline": [], "error_feedback": []}
    for arm_name, debt_enabled in (("baseline", False), ("error_feedback", True)):
        for prompt in PROMPTS:
            run = run_closed_loop_debt(
                model,
                probe,
                arbiter,
                prompt,
                data.char2idx,
                data.idx2char,
                GEN_SEED,
                debt_enabled,
            )
            if prompt == PROMPTS[0]:
                verify_debt_replay(
                    model, probe, arbiter, run, data.char2idx, data.idx2char
                )
            if not debt_enabled:
                expected = (
                    source_result.get("generations", {})
                    .get(prompt, {})
                    .get("glim", {})
                    .get("greedy")
                )
                if expected is not None and run["text"] != expected:
                    raise AssertionError("baseline no longer replays GLIM3_05 exactly")
            arm_runs[arm_name].append(run)
            print(f"[10-GEN/{arm_name}/greedy] {run['text']}")

    summaries = {name: summarize_arm(runs) for name, runs in arm_runs.items()}
    baseline = summaries["baseline"]
    debt = summaries["error_feedback"]

    def mean(summary, section, key):
        return summary[section][key]["mean"]

    baseline_repeat = mean(baseline, "text", "repeat4")
    debt_repeat = mean(debt, "text", "repeat4")
    debt_cycle = mean(debt, "text", "suffix_cycle_ratio")
    debt_unique = mean(debt, "text", "unique_char_ratio")
    debt_cross6 = debt["pairwise_6gram_jaccard"]["mean"]
    debt_switch = mean(debt, "state", "base_debt_top1_switch_rate")
    debt_state_unique = mean(debt, "state", "debt_unique_ratio")
    repeat_improvement = baseline_repeat - debt_repeat

    if abs(baseline_repeat - HISTORICAL_05_REPEAT4) > 0.02:
        raise AssertionError("baseline repeat metric does not reproduce GLIM3_05")
    quality_pass = paired_eval["debt_bpc_delta"] <= DEBT_BPC_DELTA_GATE
    switch_pass = debt_switch >= DEBT_MIN_SWITCH_RATE
    repetition_pass = (
        debt_repeat <= DEBT_REPEAT4_GATE
        and debt_cycle <= DEBT_CYCLE_GATE
        and debt_cross6 <= DEBT_CROSS6_GATE
        and debt_unique >= DEBT_UNIQUE_GATE
        and repeat_improvement >= 0.05
    )

    if quality_pass and switch_pass and repetition_pass:
        verdict = "BINARY_ERROR_FEEDBACK_PASS"
        next_step = "lock the debt rule and test a trained readout with the same state"
    elif repetition_pass and not quality_pass:
        verdict = "BINARY_ERROR_FEEDBACK_BPC_TRADEOFF_FAIL"
        next_step = "reject this debt amplitude; diversity was purchased with quality"
    elif not switch_pass:
        verdict = "BINARY_ERROR_FEEDBACK_INERT"
        next_step = "reject this formula; stored alternatives did not alter winners"
    else:
        verdict = "BINARY_ERROR_FEEDBACK_REJECT"
        next_step = "return to GLIM3_05; do not tune this debt rule without a new principle"

    if _module_digest(model, probe) != parameter_digest_before:
        raise AssertionError("frozen error-feedback experiment mutated parameters")

    additional_xnor = DEBT_BITS * (len(data.char2idx) - 1) * TOTAL_BITS
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Can signed 3-bit GLIM-frame quantization debt preserve omitted "
            "runner-up structure and break greedy phrase orbits?"
        ),
        "formula": {
            "score": "L'_t(y)=L_t(y)+dot(D_t,sign(F_y))/256",
            "repay": "D <- D-sign(D) where sign(D)==sign(F_selected)",
            "deposit": (
                "if qmargin(top1,top2)<=8, add runner-up sign only on "
                "selected/runner-up differing bits"
            ),
            "storage": "58 signed 3-bit saturating coordinates",
        },
        "source": {
            "checkpoint": SOURCE_CHECKPOINT_PATH,
            "code_version": source_result["code_version"],
            "glim_bpc": float(source_result["validation"]["glim_bpc"]),
        },
        "paired_teacher_forced": paired_eval,
        "arms": summaries,
        "effects": {
            "repeat4_delta": float(debt_repeat - baseline_repeat),
            "repeat4_improvement": float(repeat_improvement),
            "top1_switch_rate": float(debt_switch),
            "debt_state_unique_ratio": float(debt_state_unique),
        },
        "gates": {
            "quality": bool(quality_pass),
            "winner_switch": bool(switch_pass),
            "repetition": bool(repetition_pass),
        },
        "efficiency": {
            "debt_cache_bits": TOTAL_BITS * DEBT_BITS,
            "additional_xnor_eligible_per_token": int(additional_xnor),
            "parameters": 0,
            "training_graph": 0,
            "backward_calls": 0,
            "optimizer_bytes": 0,
            "packed_xnor_executed": 0,
        },
        "verdict": verdict,
        "next": next_step,
        "runs": {
            name: [_json_ready_run(run) for run in runs]
            for name, runs in arm_runs.items()
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)

    print("\n" + "=" * 118)
    print("GLIM3 10 - GLIM BINARY ERROR-FEEDBACK ARBITER VERDICT")
    print("=" * 118)
    print(
        f"BPC baseline={paired_eval['baseline_bpc']:.4f} "
        f"debt={paired_eval['debt_bpc']:.4f} "
        f"delta={paired_eval['debt_bpc_delta']:+.4f}"
    )
    print(
        f"repeat4 {baseline_repeat:.4f}->{debt_repeat:.4f} "
        f"(improvement={repeat_improvement:+.4f}) | cycle={debt_cycle:.4f} "
        f"cross6={debt_cross6:.4f} unique={debt_unique:.4f}"
    )
    print(
        f"top1-switch={debt_switch:.3f} | debt-state-unique={debt_state_unique:.3f} | "
        f"debt-cache={TOTAL_BITS * DEBT_BITS} bits | "
        f"additional-XNOR={additional_xnor:,}/tok"
    )
    print("training=0 | backward=0 | optimizer=0 | packed-XNOR executed=0")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _novelty_lookahead(model, base_logits, recurrent, history):
    quantized = torch.round(
        base_logits.float()[:, 1:] * (1 << LOGIT_QUANT_BITS)
    ).to(torch.int32)
    top_values, top_indices = quantized.topk(k=NOVELTY_TOP_K, dim=-1)
    candidate_ids = top_indices + 1
    eligible = (top_values[:, :1] - top_values) <= NOVELTY_MARGIN_Q
    bundles = []
    candidate_states = []
    for rank in range(NOVELTY_TOP_K):
        with autocast_ctx():
            next_logits, next_recurrent, next_state = model.step_token(
                candidate_ids[:, rank], recurrent
            )
        bundles.append((next_logits, next_recurrent, next_state))
        candidate_states.append(next_state)

    candidate_sign = torch.stack(
        [state.detach() >= 0 for state in candidate_states], dim=1
    )
    if history:
        history_sign = torch.stack(history[-NOVELTY_HISTORY:], dim=1)
        distances = (
            candidate_sign.unsqueeze(2) != history_sign.unsqueeze(1)
        ).float().mean(dim=-1)
        novelty = distances.min(dim=-1).values
    else:
        novelty = torch.ones(
            base_logits.size(0), NOVELTY_TOP_K, device=base_logits.device
        )
    novelty = novelty.masked_fill(~eligible, -1.0)
    selected_rank = novelty.argmax(dim=-1)
    selected_ids = candidate_ids.gather(
        1, selected_rank.unsqueeze(-1)
    ).squeeze(-1)
    adjusted = base_logits.float().clone()
    rows = torch.arange(base_logits.size(0), device=base_logits.device)
    top1_ids = candidate_ids[:, 0]
    switched = selected_ids != top1_ids
    boost = (
        adjusted[rows, top1_ids] - adjusted[rows, selected_ids]
    ).clamp_min(0.0) + NOVELTY_ESCAPE_Q / float(1 << LOGIT_QUANT_BITS)
    adjusted[rows, selected_ids] += boost * switched.float()
    return {
        "candidate_ids": candidate_ids,
        "eligible": eligible,
        "novelty": novelty,
        "selected_rank": selected_rank,
        "selected_ids": selected_ids,
        "adjusted_logits": adjusted,
        "bundles": bundles,
    }


def evaluate_next_state_novelty(model, starts, ids_array, sample_windows, seed):
    rng = np.random.default_rng(seed)
    sample_count = min(sample_windows, len(starts))
    selected = rng.choice(len(starts), size=sample_count, replace=False)
    selected_starts = starts[selected]
    base_ce_sum = 0.0
    oracle_ce_sum = 0.0
    token_count = 0
    switched = 0
    novelty_sum = 0.0
    eligible_sum = 0.0

    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(selected_starts), NOVELTY_EVAL_BATCH):
            x, y = pack_batch(
                selected_starts[offset : offset + NOVELTY_EVAL_BATCH], ids_array
            )
            recurrent = None
            history = []
            for position in range(x.size(1)):
                with autocast_ctx():
                    base_logits, recurrent, state = model.step_token(
                        x[:, position], recurrent
                    )
                history.append(state.detach() >= 0)
                lookahead = _novelty_lookahead(
                    model, base_logits, recurrent, history
                )
                adjusted = lookahead["adjusted_logits"]
                target = y[:, position]
                base_ce_sum += raw_cross_entropy(
                    base_logits.float(), target, reduction="sum"
                ).item()
                oracle_ce_sum += raw_cross_entropy(
                    adjusted, target, reduction="sum"
                ).item()
                token_count += target.numel()
                switched += (
                    base_logits.float().argmax(dim=-1)
                    != adjusted.argmax(dim=-1)
                ).sum().item()
                chosen_novelty = lookahead["novelty"].gather(
                    1, lookahead["selected_rank"].unsqueeze(-1)
                ).squeeze(-1)
                novelty_sum += chosen_novelty.clamp_min(0).sum().item()
                eligible_sum += lookahead["eligible"].sum().item()

    base_ce = base_ce_sum / max(token_count, 1)
    oracle_ce = oracle_ce_sum / max(token_count, 1)
    return {
        "windows": int(sample_count),
        "tokens": int(token_count),
        "baseline_bpc": float(base_ce / math.log(2)),
        "oracle_bpc": float(oracle_ce / math.log(2)),
        "oracle_bpc_delta": float((oracle_ce - base_ce) / math.log(2)),
        "teacher_top1_switch_rate": float(switched / max(token_count, 1)),
        "mean_selected_novelty": float(novelty_sum / max(token_count, 1)),
        "mean_eligible_candidates": float(eligible_sum / max(token_count, 1)),
    }


def run_closed_loop_novelty(
    model, probe, prompt, char2idx, idx2char, seed
):
    del seed
    prompt_ids = [char2idx.get(char, 0) for char in prompt]
    if not prompt_ids or 0 in prompt_ids:
        raise AssertionError(f"diagnostic prompt contains checkpoint OOV: {prompt!r}")
    recurrent = None
    history = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            token = torch.tensor([token_id], device=DEVICE)
            with autocast_ctx():
                base_logits, recurrent, state = model.step_token(token, recurrent)
            history.append(state.detach() >= 0)

        generated_ids = []
        generated_chars = []
        fixed_signatures = []
        coarse_signatures = []
        coarse_features = []
        state_flips = []
        switches = []
        novelty_values = []
        eligible_counts = []
        step_digests = []
        previous_sign = None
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
        agreements = []

        for _ in range(GEN_MAX_NEW_TOKENS):
            lookahead = _novelty_lookahead(
                model, base_logits, recurrent, history
            )
            adjusted_logits = lookahead["adjusted_logits"]
            selected_rank = int(lookahead["selected_rank"].item())
            next_id = int(lookahead["selected_ids"].item())
            with autocast_ctx():
                probe_logits = probe(state)
            for key, value in _distribution_stats(adjusted_logits).items():
                scorer_series["glim"][key].append(value)
            for key, value in _distribution_stats(probe_logits).items():
                scorer_series["probe"][key].append(value)
            scorer_series["glim"]["chosen_nll"].append(
                _chosen_nll(adjusted_logits, next_id)
            )
            scorer_series["probe"]["chosen_nll"].append(
                _chosen_nll(probe_logits, next_id)
            )
            base_top1 = int(base_logits[:, 1:].argmax(dim=-1).item()) + 1
            probe_top1 = int(probe_logits[:, 1:].argmax(dim=-1).item()) + 1
            switches.append(float(base_top1 != next_id))
            agreements.append(float(next_id == probe_top1))
            novelty_values.append(
                float(lookahead["novelty"][0, selected_rank].item())
            )
            eligible_counts.append(
                float(lookahead["eligible"].sum().item())
            )

            words, coarse, fixed_signature, coarse_signature = _state_codes(state)
            fixed_signatures.append(fixed_signature)
            coarse_signatures.append(coarse_signature)
            coarse_features.append(coarse)
            current_sign = words >= 0
            if previous_sign is not None:
                state_flips.append(float(np.mean(current_sign != previous_sign)))
            previous_sign = current_sign
            step_digests.append(
                _step_digest(words, adjusted_logits, probe_logits)
            )
            generated_ids.append(next_id)
            generated_chars.append(idx2char.get(next_id, ""))

            base_logits, recurrent, state = lookahead["bundles"][selected_rank]
            history.append(state.detach() >= 0)

    continuation = "".join(generated_chars)
    scorer_summary = {
        head: {key: _mean_or_zero(values) for key, values in series.items()}
        for head, series in scorer_series.items()
    }
    state_summary = {
        "fixed_word_unique_ratio": len(set(fixed_signatures)) / len(fixed_signatures),
        "coarse_sign_unique_ratio": len(set(coarse_signatures)) / len(coarse_signatures),
        "adjacent_sign_flip_rate": _mean_or_zero(state_flips),
        "positive_rate": 0.0,
        "coarse_effective_rank": _effective_rank(coarse_features),
        "base_novelty_top1_switch_rate": _mean_or_zero(switches),
        "mean_selected_novelty": _mean_or_zero(novelty_values),
        "mean_eligible_candidates": _mean_or_zero(eligible_counts),
    }
    return {
        "prompt": prompt,
        "driver_head": "glim",
        "decode_mode": "greedy",
        "seed": int(GEN_SEED),
        "continuation": continuation,
        "text": prompt + continuation,
        "text_metrics": _trajectory_text_metrics(continuation, generated_ids),
        "state_metrics": state_summary,
        "scorers": scorer_summary,
        "head_argmax_agreement": _mean_or_zero(agreements),
        "_generated_ids": generated_ids,
        "_step_digests": step_digests,
    }


def verify_novelty_replay(model, probe, run, char2idx, idx2char):
    replay = run_closed_loop_novelty(
        model, probe, run["prompt"], char2idx, idx2char, run["seed"]
    )
    if replay["_generated_ids"] != run["_generated_ids"]:
        raise AssertionError("next-state novelty replay changed generated ids")
    if replay["_step_digests"] != run["_step_digests"]:
        raise AssertionError("next-state novelty replay changed state/logit digest")


def run_next_state_novelty(data):
    model, probe, source_result = load_frozen_source(data)
    parameter_digest_before = _module_digest(model, probe)
    paired_eval = evaluate_next_state_novelty(
        model,
        data.val_starts,
        data.val_ids,
        NOVELTY_VAL_WINDOWS,
        SEED + 23000,
    )
    print(
        f"[13-BPC] windows={NOVELTY_VAL_WINDOWS} "
        f"baseline={paired_eval['baseline_bpc']:.4f} "
        f"oracle={paired_eval['oracle_bpc']:.4f} "
        f"delta={paired_eval['oracle_bpc_delta']:+.4f} "
        f"teacher-switch={paired_eval['teacher_top1_switch_rate']:.3f}"
    )

    baseline_runs = []
    novelty_runs = []
    for prompt in PROMPTS:
        baseline = run_closed_loop(
            model,
            probe,
            prompt,
            data.char2idx,
            data.idx2char,
            "glim",
            "greedy",
            GEN_SEED,
            phase_enabled=False,
        )
        expected = (
            source_result.get("generations", {})
            .get(prompt, {})
            .get("glim", {})
            .get("greedy")
        )
        if expected is not None and baseline["text"] != expected:
            raise AssertionError("baseline no longer replays GLIM3_05 exactly")
        baseline_runs.append(baseline)
        print(f"[13-GEN/baseline/greedy] {baseline['text']}")

        novelty = run_closed_loop_novelty(
            model, probe, prompt, data.char2idx, data.idx2char, GEN_SEED
        )
        if prompt == PROMPTS[0]:
            verify_novelty_replay(
                model, probe, novelty, data.char2idx, data.idx2char
            )
        novelty_runs.append(novelty)
        print(f"[13-GEN/next_state_novelty/greedy] {novelty['text']}")

    baseline_summary = summarize_arm(baseline_runs)
    novelty_summary = summarize_arm(novelty_runs)

    def mean(summary, section, key):
        return summary[section][key]["mean"]

    baseline_repeat = mean(baseline_summary, "text", "repeat4")
    novelty_repeat = mean(novelty_summary, "text", "repeat4")
    novelty_cycle = mean(novelty_summary, "text", "suffix_cycle_ratio")
    novelty_unique = mean(novelty_summary, "text", "unique_char_ratio")
    novelty_cross6 = novelty_summary["pairwise_6gram_jaccard"]["mean"]
    novelty_switch = mean(
        novelty_summary, "state", "base_novelty_top1_switch_rate"
    )
    mean_novelty = mean(
        novelty_summary, "state", "mean_selected_novelty"
    )
    repeat_improvement = baseline_repeat - novelty_repeat

    quality_pass = paired_eval["oracle_bpc_delta"] <= NOVELTY_BPC_DELTA_GATE
    switch_pass = novelty_switch >= NOVELTY_MIN_SWITCH_RATE
    repetition_pass = (
        novelty_repeat <= NOVELTY_REPEAT4_GATE
        and novelty_cycle <= NOVELTY_CYCLE_GATE
        and novelty_cross6 <= NOVELTY_CROSS6_GATE
        and novelty_unique >= NOVELTY_UNIQUE_GATE
        and repeat_improvement >= NOVELTY_MIN_REPEAT_IMPROVEMENT
    )
    if quality_pass and switch_pass and repetition_pass:
        verdict = "NEXT_STATE_NOVELTY_CAUSAL_PASS"
        next_step = "distill the lookahead into a cheap GLIM binary transition predictor"
    elif repetition_pass and not quality_pass:
        verdict = "NEXT_STATE_NOVELTY_BPC_TRADEOFF_FAIL"
        next_step = "reject state novelty; it purchased diversity with quality"
    elif not switch_pass:
        verdict = "NEXT_STATE_NOVELTY_INERT"
        next_step = "reject state novelty; near-tie candidates reach the same state"
    else:
        verdict = "NEXT_STATE_NOVELTY_REJECT"
        next_step = "reject this causal axis; do not optimize the expensive oracle"

    if _module_digest(model, probe) != parameter_digest_before:
        raise AssertionError("frozen novelty oracle mutated parameters")

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Do near-tie GLIM frames differ in the next recurrent binary state, "
            "and does choosing the least revisited state break phrase basins?"
        ),
        "source": {
            "checkpoint": SOURCE_CHECKPOINT_PATH,
            "code_version": source_result["code_version"],
            "glim_bpc": float(source_result["validation"]["glim_bpc"]),
        },
        "paired_teacher_forced": paired_eval,
        "arms": {
            "baseline": baseline_summary,
            "next_state_novelty": novelty_summary,
        },
        "effects": {
            "repeat4_improvement": float(repeat_improvement),
            "top1_switch_rate": float(novelty_switch),
            "mean_selected_hamming_novelty": float(mean_novelty),
        },
        "gates": {
            "quality": bool(quality_pass),
            "winner_switch": bool(switch_pass),
            "repetition": bool(repetition_pass),
        },
        "efficiency": {
            "history_bits": NOVELTY_HISTORY * BINARY_DIM,
            "extra_core_steps_per_token": NOVELTY_TOP_K,
            "parameters": 0,
            "training_graph": 0,
            "backward_calls": 0,
            "optimizer_bytes": 0,
            "packed_xnor_executed": 0,
        },
        "verdict": verdict,
        "next": next_step,
        "runs": {
            "baseline": [_json_ready_run(run) for run in baseline_runs],
            "next_state_novelty": [
                _json_ready_run(run) for run in novelty_runs
            ],
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)

    print("\n" + "=" * 118)
    print("GLIM3 13 - BINARY NEXT-STATE NOVELTY ORACLE VERDICT")
    print("=" * 118)
    print(
        f"BPC baseline={paired_eval['baseline_bpc']:.4f} "
        f"oracle={paired_eval['oracle_bpc']:.4f} "
        f"delta={paired_eval['oracle_bpc_delta']:+.4f}"
    )
    print(
        f"repeat4 {baseline_repeat:.4f}->{novelty_repeat:.4f} "
        f"(improvement={repeat_improvement:+.4f}) | cycle={novelty_cycle:.4f} "
        f"cross6={novelty_cross6:.4f} unique={novelty_unique:.4f}"
    )
    print(
        f"top1-switch={novelty_switch:.3f} | mean-next-state-novelty={mean_novelty:.4f} | "
        f"history={NOVELTY_HISTORY * BINARY_DIM} bits | extra-core={NOVELTY_TOP_K}x"
    )
    print("training=0 | backward=0 | optimizer=0 | packed-XNOR executed=0")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


_ROTOR_WEIGHT_LUT = np.asarray(
    [
        max(
            1,
            int(
                round(
                    ((1 << ROTOR_MASS_BITS) - 1)
                    * math.exp(
                        -(delta_q / ROTOR_LOGIT_Q)
                        * ROTOR_TEMPERATURE_DEN
                        / ROTOR_TEMPERATURE_NUM
                    )
                )
            ),
        )
        for delta_q in range(ROTOR_MAX_DELTA_Q + 1)
    ],
    dtype=np.int64,
)


def _reverse_bits16(value):
    value &= 0xFFFF
    value = ((value & 0x5555) << 1) | ((value >> 1) & 0x5555)
    value = ((value & 0x3333) << 2) | ((value >> 2) & 0x3333)
    value = ((value & 0x0F0F) << 4) | ((value >> 4) & 0x0F0F)
    return ((value << 8) | (value >> 8)) & 0xFFFF


def _fold_glim_frame(seed, frame01):
    """CRC-16 fold over a reversible GLIM frame; no token ID enters the rotor."""
    value = int(seed) & 0xFFFF
    for bit in frame01.detach().to(torch.uint8).cpu().tolist():
        feedback = ((value >> 15) ^ int(bit)) & 1
        value = (value << 1) & 0xFFFF
        if feedback:
            value ^= 0x1021
    return value or 0xACE1


def _prompt_rotor_seed(model, prompt_ids, phase_offset):
    seed = 0x1D0F ^ int(phase_offset)
    for token_id in prompt_ids:
        seed = _fold_glim_frame(seed, model.frame_table[token_id])
    return seed or 0xACE1


def _integer_mass_choice_from_topk(top_values_q, top_indices, rotor_seed, step):
    values = np.asarray(top_values_q, dtype=np.int64)
    indices = np.asarray(top_indices, dtype=np.int64)
    deltas = np.clip(values[0] - values, 0, ROTOR_MAX_DELTA_Q)
    weights = _ROTOR_WEIGHT_LUT[deltas]
    total = int(weights.sum())
    phase = _reverse_bits16((int(rotor_seed) + int(step)) & 0xFFFF)
    target = min((phase * total) >> ROTOR_MASS_BITS, total - 1)
    chosen_local = int(np.searchsorted(np.cumsum(weights), target, side="right"))
    return int(indices[chosen_local]), {
        "phase": int(phase),
        "total_mass": total,
        "chosen_rank": chosen_local,
        "chosen_weight_fraction": float(weights[chosen_local] / total),
    }


def _integer_mass_choice(logits, rotor_seed, step):
    scores = logits.detach().float().clone()
    scores[..., 0] = -torch.inf
    k = min(ROTOR_TOP_K, scores.size(-1) - 1)
    top_values, top_indices = torch.topk(scores, k=k, dim=-1)
    values_q = torch.round(top_values[0] * ROTOR_LOGIT_Q).to(torch.int32).cpu().numpy()
    indices = top_indices[0].to(torch.int64).cpu().numpy()
    return _integer_mass_choice_from_topk(values_q, indices, rotor_seed, step)


def verify_integer_mass_rotor():
    if not np.all(_ROTOR_WEIGHT_LUT[:-1] >= _ROTOR_WEIGHT_LUT[1:]):
        raise AssertionError("rotor mass LUT must be monotone")
    if len({_reverse_bits16(index) for index in range(1 << 16)}) != (1 << 16):
        raise AssertionError("bit-reversal phase is not a 16-bit permutation")
    counts = [0, 0, 0]
    cumulative = np.asarray([32768, 49152, 65536], dtype=np.int64)
    for index in range(1 << 16):
        target = _reverse_bits16(index)
        choice = int(np.searchsorted(cumulative, target, side="right"))
        counts[choice] += 1
    if counts != [32768, 16384, 16384]:
        raise AssertionError(f"rotor failed exact mass allocation: {counts}")
    logits = torch.tensor([[0.0, 2.0, 1.5, 0.5]], device=DEVICE)
    first = _integer_mass_choice(logits, 12345, 7)
    second = _integer_mass_choice(logits, 12345, 7)
    if first != second:
        raise AssertionError("integer rotor is not exactly replayable")
    print("[VERIFY-14-ROTOR] monotone LUT, exact mass allocation, and replay passed")


def evaluate_rotor_identity(model, starts, ids_array, sample_windows, seed):
    rng = np.random.default_rng(seed)
    selected = rng.choice(starts, size=min(sample_windows, len(starts)), replace=False)
    ce_sum = 0.0
    token_count = 0
    switches = []
    ranks = []
    with torch.inference_mode():
        for offset in range(0, len(selected), ROTOR_VERIFY_BATCH):
            x, y = pack_batch(selected[offset : offset + ROTOR_VERIFY_BATCH], ids_array)
            with autocast_ctx():
                logits = model(x)
            ce_sum += raw_cross_entropy(logits, y, reduction="sum").item()
            token_count += y.numel()
            scores = logits.detach().float().clone()
            scores[..., 0] = -torch.inf
            k = min(ROTOR_TOP_K, scores.size(-1) - 1)
            top_values, top_indices = torch.topk(scores, k=k, dim=-1)
            values_q = torch.round(top_values * ROTOR_LOGIT_Q).to(torch.int32).cpu().numpy()
            indices = top_indices.to(torch.int64).cpu().numpy()
            x_cpu = x.detach().cpu().numpy()
            for batch_index in range(x.size(0)):
                prompt_seed = 0x1D0F
                for token_id in x_cpu[batch_index, :8]:
                    prompt_seed = _fold_glim_frame(
                        prompt_seed, model.frame_table[int(token_id)]
                    )
                for token_index in range(x.size(1)):
                    choice, diagnostics = _integer_mass_choice_from_topk(
                        values_q[batch_index, token_index],
                        indices[batch_index, token_index],
                        prompt_seed,
                        token_index,
                    )
                    switches.append(float(choice != int(indices[batch_index, token_index, 0])))
                    ranks.append(float(diagnostics["chosen_rank"]))
    bpc = ce_sum / max(token_count, 1) / math.log(2)
    return {
        "baseline_bpc": float(bpc),
        "rotor_bpc": float(bpc),
        "rotor_bpc_delta": 0.0,
        "teacher_switch_rate": _mean_or_zero(switches),
        "teacher_chosen_rank": _mean_or_zero(ranks),
        "windows": int(len(selected)),
    }


def run_rotor_closed_loop(model, prompt, char2idx, idx2char, phase_offset):
    prompt_ids = [char2idx.get(char, 0) for char in prompt]
    if not prompt_ids or 0 in prompt_ids:
        raise AssertionError(f"rotor prompt contains checkpoint OOV: {prompt!r}")
    recurrent = None
    generated_ids = []
    generated_chars = []
    switches = []
    chosen_ranks = []
    chosen_nll = []
    state_signatures = []
    rotor_seed = _prompt_rotor_seed(model, prompt_ids, phase_offset)
    with torch.inference_mode():
        for token_id in prompt_ids:
            token = torch.tensor([token_id], device=DEVICE)
            with autocast_ctx():
                logits, recurrent, state = model.step_token(token, recurrent)
        for step in range(GEN_MAX_NEW_TOKENS):
            argmax_id = int(logits[..., 1:].argmax(dim=-1).item()) + 1
            next_id, diagnostics = _integer_mass_choice(
                logits, rotor_seed, step
            )
            generated_ids.append(next_id)
            generated_chars.append(idx2char.get(next_id, ""))
            switches.append(float(next_id != argmax_id))
            chosen_ranks.append(float(diagnostics["chosen_rank"]))
            chosen_nll.append(_chosen_nll(logits, next_id))
            words, _, fixed_signature, _ = _state_codes(state)
            del words
            state_signatures.append(fixed_signature)
            token = torch.tensor([next_id], device=DEVICE)
            with autocast_ctx():
                logits, recurrent, state = model.step_token(token, recurrent)
    continuation = "".join(generated_chars)
    return {
        "prompt": prompt,
        "phase_offset": int(phase_offset),
        "rotor_seed": int(rotor_seed),
        "continuation": continuation,
        "text": prompt + continuation,
        "text_metrics": _trajectory_text_metrics(continuation, generated_ids),
        "top1_switch_rate": _mean_or_zero(switches),
        "chosen_rank": _mean_or_zero(chosen_ranks),
        "chosen_nll": _mean_or_zero(chosen_nll),
        "state_unique_ratio": len(set(state_signatures)) / max(len(state_signatures), 1),
        "_generated_ids": generated_ids,
    }


def _rotor_summary(runs):
    text_keys = sorted(runs[0]["text_metrics"])
    grouped = {}
    for run in runs:
        grouped.setdefault(run["phase_offset"], []).append(run["continuation"])
    cross_prompt = [
        pairwise_ngram_jaccard(texts, width=6) for texts in grouped.values()
    ]
    return {
        "runs": len(runs),
        "text": {
            key: _summary_stats([run["text_metrics"][key] for run in runs])
            for key in text_keys
        },
        "pairwise_6gram_jaccard": _summary_stats(cross_prompt),
        "top1_switch_rate": _summary_stats([run["top1_switch_rate"] for run in runs]),
        "chosen_rank": _summary_stats([run["chosen_rank"] for run in runs]),
        "chosen_nll": _summary_stats([run["chosen_nll"] for run in runs]),
        "state_unique_ratio": _summary_stats([run["state_unique_ratio"] for run in runs]),
    }


def run_integer_mass_rotor(data):
    verify_integer_mass_rotor()
    model, probe, source_result = load_frozen_source(data)
    del probe
    paired_eval = evaluate_rotor_identity(
        model,
        data.val_starts,
        data.val_ids,
        ROTOR_VERIFY_WINDOWS,
        SEED + 14000,
    )
    print(
        f"[14-BPC] windows={paired_eval['windows']} "
        f"baseline={paired_eval['baseline_bpc']:.4f} rotor={paired_eval['rotor_bpc']:.4f} "
        f"delta={paired_eval['rotor_bpc_delta']:+.4f} "
        f"teacher-switch={paired_eval['teacher_switch_rate']:.3f}"
    )

    baseline_runs = []
    rotor_runs = []
    for prompt in PROMPTS:
        baseline = run_closed_loop(
            model, DetachedSemanticProbe(BINARY_DIM, len(data.char2idx)).to(DEVICE).eval(),
            prompt, data.char2idx, data.idx2char, "glim", "greedy", GEN_SEED
        )
        baseline_runs.append(baseline)
        print(f"[14-GEN/baseline/greedy] {baseline['text']}")
        for phase_offset in ROTOR_PHASE_OFFSETS:
            run = run_rotor_closed_loop(
                model, prompt, data.char2idx, data.idx2char, phase_offset
            )
            rotor_runs.append(run)
            if phase_offset == ROTOR_PHASE_OFFSETS[0]:
                print(f"[14-GEN/integer_rotor/{phase_offset}] {run['text']}")

    baseline_repeat = _mean_or_zero(
        [run["text_metrics"]["repeat4"] for run in baseline_runs]
    )
    summary = _rotor_summary(rotor_runs)
    rotor_repeat = summary["text"]["repeat4"]["mean"]
    rotor_cycle = summary["text"]["suffix_cycle_ratio"]["mean"]
    rotor_unique = summary["text"]["unique_char_ratio"]["mean"]
    rotor_cross6 = summary["pairwise_6gram_jaccard"]["mean"]
    rotor_switch = summary["top1_switch_rate"]["mean"]
    gates = {
        "distribution_identity": paired_eval["rotor_bpc_delta"] == 0.0,
        "repeat4": rotor_repeat <= ROTOR_REPEAT4_GATE,
        "suffix_cycle": rotor_cycle <= ROTOR_CYCLE_GATE,
        "cross_prompt": rotor_cross6 <= ROTOR_CROSS6_GATE,
        "unique": rotor_unique >= ROTOR_UNIQUE_GATE,
        "active": rotor_switch >= ROTOR_MIN_SWITCH_RATE,
    }
    if all(gates.values()):
        verdict = "INTEGER_MASS_ROTOR_ESCAPE_PASS"
        next_step = (
            "GLIM3_15: move the rotor-selected frame inside the recurrent training path; "
            "test whether the body learns the escaped closed-loop trajectory"
        )
    else:
        verdict = "INTEGER_MASS_ROTOR_REJECT"
        next_step = (
            "reject deterministic mass allocation; do not tune rotor temperature or phase"
        )

    result = {
        "code_version": CODE_VERSION,
        "source_checkpoint": SOURCE_CHECKPOINT_PATH,
        "source_result": source_result,
        "operator": {
            "top_k": ROTOR_TOP_K,
            "mass_bits": ROTOR_MASS_BITS,
            "logit_q": ROTOR_LOGIT_Q,
            "temperature_rational": [ROTOR_TEMPERATURE_NUM, ROTOR_TEMPERATURE_DEN],
            "phase_offsets": list(ROTOR_PHASE_OFFSETS),
            "random_calls": 0,
        },
        "paired_eval": paired_eval,
        "baseline_repeat4": baseline_repeat,
        "rotor_summary": summary,
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "training": 0,
            "backward": 0,
            "optimizer": 0,
            "parameter_change": 0,
            "rotor_state_bits": 32,
            "packed_xnor_executed": 0,
        },
        "runs": {
            "baseline": [_json_ready_run(run) for run in baseline_runs],
            "integer_rotor": [_json_ready_run(run) for run in rotor_runs],
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 14 - INTEGER PROBABILITY-MASS ROTOR VERDICT")
    print("=" * 118)
    print(
        f"BPC baseline={paired_eval['baseline_bpc']:.4f} rotor={paired_eval['rotor_bpc']:.4f} "
        f"delta={paired_eval['rotor_bpc_delta']:+.4f}"
    )
    print(
        f"repeat4 {baseline_repeat:.4f}->{rotor_repeat:.4f} | cycle={rotor_cycle:.4f} "
        f"cross6={rotor_cross6:.4f} unique={rotor_unique:.4f}"
    )
    print(
        f"top1-switch={rotor_switch:.3f} chosen-rank={summary['chosen_rank']['mean']:.2f} "
        f"chosen-NLL={summary['chosen_nll']['mean']:.3f} state-unique={summary['state_unique_ratio']['mean']:.3f}"
    )
    print(
        "rotor-state=32 bits | runtime=random 0, integer LUT/add/compare | "
        "training=0 backward=0 optimizer=0 packed-XNOR executed=0"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _pack_length(starts, ids_array, length):
    offsets = np.arange(length + 1, dtype=np.int64)
    sequences = ids_array[starts[:, None] + offsets[None, :]]
    return (
        torch.as_tensor(sequences[:, :-1], dtype=torch.long, device=DEVICE),
        torch.as_tensor(sequences[:, 1:], dtype=torch.long, device=DEVICE),
    )


def _detach_recurrent(recurrent):
    return [(a.detach(), b.detach(), int(position)) for a, b, position in recurrent]


def _batch_rotor_choices(logits, seeds, step):
    scores = logits.detach().float().clone()
    scores[..., 0] = -torch.inf
    k = min(ROTOR_TOP_K, scores.size(-1) - 1)
    top_values, top_indices = torch.topk(scores, k=k, dim=-1)
    values_q = torch.round(top_values * ROTOR_LOGIT_Q).to(torch.int32).cpu().numpy()
    indices = top_indices.to(torch.int64).cpu().numpy()
    choices = []
    for batch_index, rotor_seed in enumerate(seeds):
        choice, _ = _integer_mass_choice_from_topk(
            values_q[batch_index], indices[batch_index], rotor_seed, step
        )
        choices.append(choice)
    return torch.tensor(choices, dtype=torch.long, device=DEVICE)


def _rollout_seeds(model, warm_ids):
    seeds = []
    ids_cpu = warm_ids.detach().cpu().numpy()
    for batch_index in range(warm_ids.size(0)):
        seed = 0x1D0F
        for token_id in ids_cpu[batch_index]:
            seed = _fold_glim_frame(seed, model.frame_table[int(token_id)])
        seeds.append(seed)
    return seeds


def rotor_rollout_loss(model, sequences):
    warm_ids = sequences[:, :ADAPT_ROLLOUT_WARM]
    targets = sequences[
        :, ADAPT_ROLLOUT_WARM : ADAPT_ROLLOUT_WARM + ADAPT_ROLLOUT_HORIZON
    ]
    seeds = _rollout_seeds(model, warm_ids)
    recurrent = None
    with torch.no_grad():
        for token_index in range(ADAPT_ROLLOUT_WARM - 1):
            _, recurrent, _ = model.step_token(
                warm_ids[:, token_index], recurrent
            )
    recurrent = _detach_recurrent(recurrent)
    logits, recurrent, _ = model.step_token(
        warm_ids[:, ADAPT_ROLLOUT_WARM - 1], recurrent
    )
    losses = []
    switches = []
    for horizon_step in range(ADAPT_ROLLOUT_HORIZON):
        losses.append(training_cross_entropy(logits, targets[:, horizon_step]))
        next_ids = _batch_rotor_choices(logits, seeds, horizon_step)
        with torch.no_grad():
            argmax_ids = logits[..., 1:].argmax(dim=-1) + 1
            switches.append((next_ids != argmax_ids).float().mean())
        if horizon_step + 1 < ADAPT_ROLLOUT_HORIZON:
            logits, recurrent, _ = model.step_token(next_ids, recurrent)
    return torch.stack(losses).mean(), torch.stack(switches).mean()


def _greedy_summary(runs):
    continuations = [run["continuation"] for run in runs]
    return {
        "repeat4": _mean_or_zero([run["text_metrics"]["repeat4"] for run in runs]),
        "suffix_cycle_ratio": _mean_or_zero(
            [run["text_metrics"]["suffix_cycle_ratio"] for run in runs]
        ),
        "unique_char_ratio": _mean_or_zero(
            [run["text_metrics"]["unique_char_ratio"] for run in runs]
        ),
        "pairwise_6gram_jaccard": pairwise_ngram_jaccard(continuations, width=6),
        "state_unique_ratio": _mean_or_zero(
            [run["state_metrics"]["fixed_word_unique_ratio"] for run in runs]
        ),
    }


def _run_greedy_set(model, probe, data, label, print_text):
    runs = []
    for prompt in PROMPTS:
        run = run_closed_loop(
            model,
            probe,
            prompt,
            data.char2idx,
            data.idx2char,
            "glim",
            "greedy",
            GEN_SEED,
        )
        runs.append(run)
        if print_text:
            print(f"[15-GEN/{label}/greedy] {run['text']}")
    return runs, _greedy_summary(runs)


def run_rotor_recurrent_adaptation(data):
    verify_integer_mass_rotor()
    model, probe, source_result = load_frozen_source(data)
    verify_binary_invariants(model, len(data.char2idx))
    output_digest_before = _module_digest(model.input_compiler, model.output_register)
    context_digest_before = _module_digest(model.context_layers)

    pre_eval = evaluate(
        model, probe, data.val_starts, data.val_ids, VERIFY_VAL_WINDOWS, SEED + 15000
    )
    pre_runs, pre_greedy = _run_greedy_set(
        model, probe, data, "before", print_text=False
    )
    print(
        f"[15-BEFORE] BPC={pre_eval['glim_bpc']:.4f} "
        f"repeat4={pre_greedy['repeat4']:.4f} cycle={pre_greedy['suffix_cycle_ratio']:.4f}"
    )

    model.requires_grad_(False)
    for parameter in model.context_layers.parameters():
        parameter.requires_grad_(True)
    probe.requires_grad_(False).eval()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=ADAPT_LR, weight_decay=ADAPT_WEIGHT_DECAY
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER) if USE_SCALER else None
    rng = np.random.default_rng(SEED + 15001)
    started = time.perf_counter()
    history = []
    model.train()

    max_teacher_start = len(data.text_ids) - ADAPT_TEACHER_SEQ - 1
    max_rollout_start = (
        len(data.text_ids)
        - ADAPT_ROLLOUT_WARM
        - ADAPT_ROLLOUT_HORIZON
        - 1
    )
    for step in range(1, ADAPT_STEPS + 1):
        teacher_starts = rng.integers(
            0, max_teacher_start, size=ADAPT_TEACHER_BATCH, dtype=np.int64
        )
        rollout_starts = rng.integers(
            0, max_rollout_start, size=ADAPT_ROLLOUT_BATCH, dtype=np.int64
        )
        teacher_x, teacher_y = _pack_length(
            teacher_starts, data.text_ids, ADAPT_TEACHER_SEQ
        )
        rollout_sequences = torch.as_tensor(
            data.text_ids[
                rollout_starts[:, None]
                + np.arange(
                    ADAPT_ROLLOUT_WARM + ADAPT_ROLLOUT_HORIZON,
                    dtype=np.int64,
                )[None, :]
            ],
            dtype=torch.long,
            device=DEVICE,
        )
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx():
            teacher_logits = model(teacher_x)
            teacher_loss = training_cross_entropy(teacher_logits, teacher_y)
            rollout_loss, rollout_switch = rotor_rollout_loss(
                model, rollout_sequences
            )
            total_loss = teacher_loss + ADAPT_ROLLOUT_WEIGHT * rollout_loss
        if not torch.isfinite(total_loss).item():
            raise FloatingPointError(f"non-finite adaptation loss at step {step}")
        if USE_SCALER:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
            optimizer.step()
        if not torch.isfinite(grad_norm).item():
            raise FloatingPointError(f"non-finite adaptation gradient at step {step}")
        with torch.no_grad():
            for parameter in trainable:
                parameter.clamp_(-1, 1)
        record = {
            "step": step,
            "teacher_loss": float(teacher_loss.item()),
            "rollout_loss": float(rollout_loss.item()),
            "rollout_switch": float(rollout_switch.item()),
            "grad_norm": float(grad_norm),
        }
        history.append(record)
        if step == 1 or step % 10 == 0:
            print(
                f"[15-TRAIN] {step}/{ADAPT_STEPS} teacher={record['teacher_loss']:.4f} "
                f"rotor={record['rollout_loss']:.4f} switch={record['rollout_switch']:.3f} "
                f"grad={record['grad_norm']:.3f}"
            )

    elapsed = time.perf_counter() - started
    model.eval()
    post_eval = evaluate(
        model, probe, data.val_starts, data.val_ids, VERIFY_VAL_WINDOWS, SEED + 15000
    )
    post_runs, post_greedy = _run_greedy_set(
        model, probe, data, "adapted", print_text=True
    )
    rotor_runs = []
    for prompt in PROMPTS:
        run = run_rotor_closed_loop(
            model, prompt, data.char2idx, data.idx2char, 0
        )
        rotor_runs.append(run)
        print(f"[15-GEN/adapted-rotor] {run['text']}")
    rotor_summary = _rotor_summary(rotor_runs)

    if _module_digest(model.input_compiler, model.output_register) != output_digest_before:
        raise AssertionError("15 changed the frozen input/output geometry")
    context_changed = _module_digest(model.context_layers) != context_digest_before
    bpc_delta = post_eval["glim_bpc"] - pre_eval["glim_bpc"]
    repeat_improvement = pre_greedy["repeat4"] - post_greedy["repeat4"]
    gates = {
        "context_changed": context_changed,
        "bpc": bpc_delta <= ADAPT_BPC_DELTA_GATE,
        "greedy_repeat4": post_greedy["repeat4"] <= ADAPT_GREEDY_REPEAT_GATE,
        "greedy_cycle": (
            post_greedy["suffix_cycle_ratio"] <= ADAPT_GREEDY_CYCLE_GATE
        ),
        "greedy_cross_prompt": (
            post_greedy["pairwise_6gram_jaccard"] <= ADAPT_GREEDY_CROSS6_GATE
        ),
        "greedy_unique": (
            post_greedy["unique_char_ratio"] >= ADAPT_GREEDY_UNIQUE_GATE
        ),
    }
    if all(gates.values()):
        verdict = "ROTOR_TRAJECTORY_INTERNALIZED"
        next_step = (
            "GLIM3_16: remove the external rotor and continue the adapted recurrent body"
        )
    else:
        verdict = "ROTOR_TRAJECTORY_ADAPTATION_FAIL"
        next_step = (
            "keep 14 as a valid deterministic output operator; reject recurrent adaptation"
        )

    result = {
        "code_version": CODE_VERSION,
        "source_checkpoint": SOURCE_CHECKPOINT_PATH,
        "source_result": source_result,
        "configuration": {
            "steps": ADAPT_STEPS,
            "teacher_batch": ADAPT_TEACHER_BATCH,
            "teacher_seq": ADAPT_TEACHER_SEQ,
            "rollout_batch": ADAPT_ROLLOUT_BATCH,
            "rollout_warm": ADAPT_ROLLOUT_WARM,
            "rollout_horizon": ADAPT_ROLLOUT_HORIZON,
            "rollout_weight": ADAPT_ROLLOUT_WEIGHT,
            "lr": ADAPT_LR,
            "trainable": "context_layers_only",
        },
        "pre_validation": pre_eval,
        "post_validation": post_eval,
        "bpc_delta": float(bpc_delta),
        "pre_greedy": pre_greedy,
        "post_greedy": post_greedy,
        "repeat4_improvement": float(repeat_improvement),
        "post_rotor": rotor_summary,
        "train_history": history,
        "elapsed_seconds": float(elapsed),
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "backward_calls": ADAPT_STEPS,
            "optimizer": "AdamW context only",
            "packed_xnor_executed": 0,
            "rotor_runtime_random_calls": 0,
        },
        "runs": {
            "pre_greedy": [_json_ready_run(run) for run in pre_runs],
            "post_greedy": [_json_ready_run(run) for run in post_runs],
            "post_rotor": [_json_ready_run(run) for run in rotor_runs],
        },
    }
    payload = {
        "model_state": model.state_dict(),
        "probe_state": probe.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "char2idx": data.char2idx,
        "result": result,
    }
    torch.save(payload, ADAPTED_CHECKPOINT_PATH)
    _atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 15 - ROTOR-FED RECURRENT ADAPTATION VERDICT")
    print("=" * 118)
    print(
        f"BPC {pre_eval['glim_bpc']:.4f}->{post_eval['glim_bpc']:.4f} "
        f"delta={bpc_delta:+.4f} | repeat4 {pre_greedy['repeat4']:.4f}->"
        f"{post_greedy['repeat4']:.4f} improvement={repeat_improvement:+.4f}"
    )
    print(
        f"greedy cycle={post_greedy['suffix_cycle_ratio']:.4f} "
        f"cross6={post_greedy['pairwise_6gram_jaccard']:.4f} "
        f"unique={post_greedy['unique_char_ratio']:.4f} | "
        f"rotor repeat4={rotor_summary['text']['repeat4']['mean']:.4f}"
    )
    print(
        f"steps={ADAPT_STEPS} elapsed={elapsed:.1f}s trainable=context-only "
        "packed-XNOR executed=0"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    print(f"[SAVE] {ADAPTED_CHECKPOINT_PATH}")
    return result


def _round_divide_even_numpy20(values, divisor):
    values = np.asarray(values, dtype=np.int64)
    absolute = np.abs(values)
    quotient = absolute // divisor
    remainder = absolute - quotient * divisor
    half = divisor // 2
    increment = (remainder > half) | ((remainder == half) & ((quotient & 1) == 1))
    rounded = quotient + increment.astype(np.int64)
    return np.where(values < 0, -rounded, rounded)


def _pack_bitplanes20(values_q3):
    values = np.asarray(values_q3, dtype=np.int16)
    unsigned = values & 0x3F
    planes = []
    for bit in range(6):
        bits = ((unsigned >> bit) & 1).astype(np.uint8)
        packed_bytes = np.packbits(bits, axis=-1, bitorder="little")
        planes.append(packed_bytes.view(np.uint64))
    return np.stack(planes, axis=0)


def _reverse_bits20(value, bits):
    result = 0
    for _ in range(bits):
        result = (result << 1) | (value & 1)
        value >>= 1
    return result


_PACKED_WEIGHT_LUT20 = np.asarray(
    [
        max(
            1,
            int(
                round(
                    255
                    * math.exp(
                        -(delta_q / ROTOR_LOGIT_Q)
                        * ROTOR_TEMPERATURE_DEN
                        / ROTOR_TEMPERATURE_NUM
                    )
                )
            ),
        )
        for delta_q in range(ROTOR_MAX_DELTA_Q + 1)
    ],
    dtype=np.int64,
)

_BYTE_POPCOUNT20 = np.asarray([int(value).bit_count() for value in range(256)], dtype=np.uint8)


def _packed_popcount20(values):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values).sum(axis=-1, dtype=np.int64)
    byte_view = np.ascontiguousarray(values).view(np.uint8)
    return _BYTE_POPCOUNT20[byte_view].sum(axis=-1, dtype=np.int64)


class PackedBitSliceReadout20:
    def __init__(self, model):
        with torch.inference_mode():
            prototypes, frame_bias = model.output_register()
        prototype_q3 = torch.round(prototypes.float() * 8).to(torch.int8).cpu().numpy()
        self.prototype_planes = _pack_bitplanes20(prototype_q3).copy()
        self.bias_q3 = torch.round(frame_bias.float() * 8).to(torch.int32).cpu().numpy()
        self.vocab_size = prototype_q3.shape[0]
        self.words_per_plane = prototype_q3.shape[1] // 64
        self.score_divisor_q = int(power_of_two_divisor(model.dim))

    def dot(self, state_q3):
        state_planes = _pack_bitplanes20(np.asarray(state_q3, dtype=np.int8))
        if state_planes.ndim == 3:
            state_planes = state_planes[:, 0, :]
        accumulator = np.zeros(self.vocab_size, dtype=np.int64)
        for state_bit, state_coefficient in enumerate(PACKED_WORD_COEFFICIENTS):
            state_words = state_planes[state_bit][None, :]
            for prototype_bit, prototype_coefficient in enumerate(PACKED_WORD_COEFFICIENTS):
                intersections = np.bitwise_and(
                    self.prototype_planes[prototype_bit], state_words
                )
                counts = _packed_popcount20(intersections)
                accumulator += (
                    int(state_coefficient)
                    * int(prototype_coefficient)
                    * counts
                )
        return accumulator

    def scores_q6(self, state):
        state_q3 = torch.round(state.detach().float() * 8).to(torch.int8).cpu().numpy()[0]
        scores = (
            _round_divide_even_numpy20(self.dot(state_q3), self.score_divisor_q)
            + self.bias_q3.astype(np.int64) * 8
        ).astype(np.int32)
        scores[0] = np.iinfo(np.int32).min // 4
        return scores


def _core_step20(model, token_ids, recurrent_states):
    state = model.encode_frames(model.frame_table[token_ids])
    if state.ndim == 3:
        state = state[:, 0]
    if recurrent_states is None:
        recurrent_states = [None] * model.n_layers
    next_recurrent = []
    for layer, cache in zip(model.context_layers, recurrent_states):
        state, next_cache, _ = layer.step(state, cache=cache)
        next_recurrent.append(next_cache)
    return next_recurrent, state


def _packed_choice20(scores_q6, seed, step):
    token_ids = np.arange(len(scores_q6), dtype=np.int64)
    order = np.lexsort((token_ids, -scores_q6.astype(np.int64)))
    candidates = order[:16]
    values = scores_q6[candidates].astype(np.int64)
    deltas = np.clip(values[0] - values, 0, ROTOR_MAX_DELTA_Q)
    weights = _PACKED_WEIGHT_LUT20[deltas]
    total = int(weights.sum())
    phase = _reverse_bits20((int(seed) + int(step)) & 0xFF, 8)
    target = min((phase * total) >> 8, total - 1)
    rank = int(np.searchsorted(np.cumsum(weights), target, side="right"))
    return int(candidates[rank])


def _packed_prompt_seed20(model, prompt_ids):
    seed = 0x1D0F
    for token_id in prompt_ids:
        seed = _fold_glim_frame(seed, model.frame_table[token_id])
    return seed & 0xFF


def generate_packed20(model, prompt, char2idx, idx2char):
    model.eval()
    prompt_ids = [char2idx.get(char, 0) for char in prompt]
    if not prompt_ids or 0 in prompt_ids:
        raise AssertionError(f"packed prompt contains checkpoint OOV: {prompt!r}")
    readout = PackedBitSliceReadout20(model)
    seed = _packed_prompt_seed20(model, prompt_ids)
    recurrent = None
    generated_ids = []
    generated_chars = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            token = torch.tensor([token_id], device=DEVICE)
            with autocast_ctx():
                recurrent, state = _core_step20(model, token, recurrent)
        for step in range(GEN_MAX_NEW_TOKENS):
            scores_q6 = readout.scores_q6(state)
            next_id = _packed_choice20(scores_q6, seed, step)
            generated_ids.append(next_id)
            generated_chars.append(idx2char.get(next_id, ""))
            token = torch.tensor([next_id], device=DEVICE)
            with autocast_ctx():
                recurrent, state = _core_step20(model, token, recurrent)
    continuation = "".join(generated_chars)
    return {
        "prompt": prompt,
        "continuation": continuation,
        "text": prompt + continuation,
        "metrics": _trajectory_text_metrics(continuation, generated_ids),
        "packed_words_per_token": int(
            36 * readout.vocab_size * readout.words_per_plane
        ),
    }


def packed_generation_set21(model, data, label):
    runs = []
    for prompt in PROMPTS:
        run = generate_packed20(model, prompt, data.char2idx, data.idx2char)
        runs.append(run)
        print(f"[21-GEN/{label}/packed] {run['text']}")
    continuations = [run["continuation"] for run in runs]
    summary = {
        "repeat4": _mean_or_zero([run["metrics"]["repeat4"] for run in runs]),
        "cycle": _mean_or_zero(
            [run["metrics"]["suffix_cycle_ratio"] for run in runs]
        ),
        "unique": _mean_or_zero(
            [run["metrics"]["unique_char_ratio"] for run in runs]
        ),
        "cross6": pairwise_ngram_jaccard(continuations, width=6),
        "packed_words_per_token": runs[0]["packed_words_per_token"],
    }
    return runs, summary


def _set_continue_lr21(optimizer, step):
    progress = (step - 1) / max(CONTINUE_STEPS - 1, 1)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    learning_rate = CONTINUE_END_LR + (
        CONTINUE_START_LR - CONTINUE_END_LR
    ) * cosine
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    return learning_rate


def load_20_source21(data):
    if not os.path.exists(SOURCE_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"GLIM3_20 checkpoint not found: {SOURCE_CHECKPOINT_PATH}"
        )
    payload = _torch_load_checkpoint(SOURCE_CHECKPOINT_PATH)
    required = {
        "model_state",
        "probe_state",
        "core_optimizer_state",
        "probe_optimizer_state",
        "char2idx",
        "result",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise KeyError(f"GLIM3_20 checkpoint missing keys: {missing}")
    source_result = payload["result"]
    if source_result.get("code_version") != "GLIM3_20":
        raise AssertionError("21 must start from the exact GLIM3_20 checkpoint")
    if payload["char2idx"] != data.char2idx:
        raise AssertionError(
            "corpus-derived vocabulary differs from the checkpoint vocabulary"
        )
    source_eval = source_result.get("final_validation")
    if not source_eval or int(source_eval.get("windows", 0)) != FINAL_VAL_WINDOWS:
        raise AssertionError("20 checkpoint lacks the registered 1024-window result")
    if abs(float(source_eval["glim_bpc"]) - 4.171302470469987) > 1e-6:
        raise AssertionError("20 source BPC differs from the registered anchor")

    model = GLIMBitWordLM(data.frame_table.to(DEVICE)).to(DEVICE)
    probe = DetachedSemanticProbe(BINARY_DIM, len(data.char2idx)).to(DEVICE)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
    model.requires_grad_(False).eval()
    probe.requires_grad_(False).eval()
    print(
        f"[SOURCE-21] {SOURCE_CHECKPOINT_PATH} | "
        f"BPC={source_eval['glim_bpc']:.4f} probe={source_eval['probe_bpc']:.4f} | "
        "strict-load=PASS vocab=PASS windows=1024"
    )
    return model, probe, payload, source_result, source_eval


def run_teacher_scale_packed21(data):
    model, probe, payload, source_result, source_eval = load_20_source21(data)
    verify_binary_invariants(model, len(data.char2idx))
    model.requires_grad_(True)
    probe.requires_grad_(True)
    source_packed_runs, source_packed = packed_generation_set21(
        model, data, "source"
    )
    print(
        f"[21-SOURCE] BPC={source_eval['glim_bpc']:.4f} "
        f"packed-repeat4={source_packed['repeat4']:.4f}"
    )

    core_optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONTINUE_START_LR, weight_decay=0.01
    )
    probe_optimizer = torch.optim.AdamW(
        probe.parameters(), lr=CONTINUE_START_LR, weight_decay=0.01
    )
    if "core_optimizer_state" in payload:
        core_optimizer.load_state_dict(payload["core_optimizer_state"])
    if "probe_optimizer_state" in payload:
        probe_optimizer.load_state_dict(payload["probe_optimizer_state"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER) if USE_SCALER else None

    rng = np.random.default_rng(SEED + 21001)
    sampled_count = min(len(data.train_starts), CONTINUE_STEPS * BATCH_SIZE)
    sampled_indices = rng.choice(
        len(data.train_starts), size=sampled_count, replace=False, shuffle=True
    )
    shuffled_starts = data.train_starts[sampled_indices]
    model.train()
    probe.train()
    history = []
    generation_history = {
        "source": {"runs": source_packed_runs, "summary": source_packed}
    }
    started = time.perf_counter()

    for step, offset in enumerate(
        range(0, len(shuffled_starts), BATCH_SIZE), start=1
    ):
        if step > CONTINUE_STEPS:
            break
        starts = shuffled_starts[offset : offset + BATCH_SIZE]
        x, y = pack_batch(starts, data.text_ids)
        core_lr = _set_continue_lr21(core_optimizer, step)
        probe_lr = _set_continue_lr21(probe_optimizer, step)
        core_optimizer.zero_grad(set_to_none=True)
        probe_optimizer.zero_grad(set_to_none=True)
        with autocast_ctx():
            logits, states = model(x, return_states=True)
            core_loss = training_cross_entropy(logits, y)
            probe_states = states[:, PROBE_STRIDE - 1 :: PROBE_STRIDE]
            probe_targets = y[:, PROBE_STRIDE - 1 :: PROBE_STRIDE]
            probe_logits = probe(probe_states)
            probe_loss = training_cross_entropy(probe_logits, probe_targets)
            total_loss = core_loss + probe_loss
        if not torch.isfinite(total_loss).item():
            raise FloatingPointError(f"non-finite loss at continuation step {step}")
        if USE_SCALER:
            scaler.scale(total_loss).backward()
            scaler.unscale_(core_optimizer)
            scaler.unscale_(probe_optimizer)
            core_grad = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            probe_grad = torch.nn.utils.clip_grad_norm_(probe.parameters(), MAX_GRAD_NORM)
            scaler.step(core_optimizer)
            scaler.step(probe_optimizer)
            scaler.update()
        else:
            total_loss.backward()
            core_grad = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            probe_grad = torch.nn.utils.clip_grad_norm_(probe.parameters(), MAX_GRAD_NORM)
            core_optimizer.step()
            probe_optimizer.step()
        if not torch.isfinite(core_grad).item() or not torch.isfinite(probe_grad).item():
            raise FloatingPointError(f"non-finite gradient at continuation step {step}")
        clamp_binary_latents(model)
        record = {
            "step": step,
            "core_loss": float(core_loss.item()),
            "probe_loss": float(probe_loss.item()),
            "core_grad": float(core_grad),
            "probe_grad": float(probe_grad),
            "core_lr": float(core_lr),
            "probe_lr": float(probe_lr),
        }
        history.append(record)
        if step == 1 or step % 100 == 0:
            print(
                f"[21-TRAIN] {step}/{CONTINUE_STEPS} core={record['core_loss']:.4f} "
                f"probe={record['probe_loss']:.4f} grad={record['core_grad']:.3f} "
                f"lr={record['core_lr']:.2e}"
            )
        if step in CONTINUE_GENERATION_STEPS:
            mini = evaluate(
                model,
                probe,
                data.val_starts,
                data.val_ids,
                MINI_VAL_WINDOWS,
                SEED + 21000,
            )
            packed_runs, packed_summary = packed_generation_set21(
                model, data, str(step)
            )
            generation_history[str(step)] = {
                "validation": mini,
                "runs": packed_runs,
                "summary": packed_summary,
            }
            print(
                f"[21-CHECK/{step}] BPC={mini['glim_bpc']:.4f} "
                f"repeat4={packed_summary['repeat4']:.4f} "
                f"cycle={packed_summary['cycle']:.4f} unique={packed_summary['unique']:.4f}"
            )
            resume_payload = {
                "model_state": model.state_dict(),
                "probe_state": probe.state_dict(),
                "core_optimizer_state": core_optimizer.state_dict(),
                "probe_optimizer_state": probe_optimizer.state_dict(),
                "scaler_state": scaler.state_dict() if scaler is not None else None,
                "char2idx": data.char2idx,
                "completed_steps": step,
                "train_history": history,
                "generation_history": generation_history,
                "source_checkpoint": SOURCE_CHECKPOINT_PATH,
            }
            torch.save(resume_payload, RESUME_CHECKPOINT_PATH)
            print(f"[21-RESUME] step={step} path={RESUME_CHECKPOINT_PATH}")
            model.train()
            probe.train()

    elapsed = time.perf_counter() - started
    model.eval()
    probe.eval()
    final_eval = evaluate(
        model, probe, data.val_starts, data.val_ids, FINAL_VAL_WINDOWS, SEED + 20000
    )
    final_packed_runs, final_packed = packed_generation_set21(
        model, data, "final"
    )
    final_prototypes = prototype_metrics(model)
    bpc_gain = source_eval["glim_bpc"] - final_eval["glim_bpc"]
    gates = {
        "bpc": final_eval["glim_bpc"] <= CONTINUE_BPC_GATE,
        "bpc_gain": bpc_gain >= CONTINUE_BPC_GAIN_GATE,
        "prototype_unique": final_prototypes["unique_rate"] == 1.0,
        "repeat4": final_packed["repeat4"] <= CONTINUE_REPEAT4_GATE,
        "cycle": final_packed["cycle"] <= CONTINUE_CYCLE_GATE,
        "cross6": final_packed["cross6"] <= CONTINUE_CROSS6_GATE,
        "unique": final_packed["unique"] >= CONTINUE_UNIQUE_GATE,
    }
    trajectory_gates = all(
        gates[name]
        for name in ("prototype_unique", "repeat4", "cycle", "cross6", "unique")
    )
    partial_quality = (
        final_eval["glim_bpc"] <= CONTINUE_PARTIAL_BPC_GATE
        and bpc_gain >= CONTINUE_PARTIAL_GAIN_GATE
    )
    if all(gates.values()):
        verdict = "GLIM2_1K_LEVEL_PACKED_PASS"
        next_step = "freeze the 21 quality anchor; implement and benchmark the packed recurrent core"
    elif trajectory_gates and partial_quality:
        verdict = "TWO_K_TEACHER_SCALING_PARTIAL"
        next_step = "inspect the registered curve before authorizing another horizon extension"
    else:
        verdict = "TWO_K_TEACHER_SCALING_FAIL"
        next_step = "retain GLIM3_20; reject this 2k continuation schedule"

    efficiency = efficiency_summary(model, probe, len(data.char2idx))
    result = {
        "code_version": CODE_VERSION,
        "source_checkpoint": SOURCE_CHECKPOINT_PATH,
        "source_result": source_result,
        "configuration": {
            "continue_steps": CONTINUE_STEPS,
            "source": "GLIM3_20",
            "batch_size": BATCH_SIZE,
            "seq_len": SEQ_LEN,
            "start_lr": CONTINUE_START_LR,
            "end_lr": CONTINUE_END_LR,
            "source_and_final_validation_windows": FINAL_VAL_WINDOWS,
            "source_and_final_validation_seed": SEED + 20000,
            "loss": "original teacher-forced GLIM + detached probe",
            "rotor_in_loss": False,
            "self_fed_in_loss": False,
            "packed_rotor": "k16/q8/p8",
        },
        "source_validation": source_eval,
        "final_validation": final_eval,
        "bpc_gain": float(bpc_gain),
        "final_prototypes": final_prototypes,
        "final_packed_generation": final_packed,
        "train_history": history,
        "generation_history": generation_history,
        "final_runs": final_packed_runs,
        "elapsed_seconds": float(elapsed),
        "efficiency": efficiency,
        "gates": gates,
        "trajectory_gates_pass": trajectory_gates,
        "partial_quality_pass": partial_quality,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "backward_calls": CONTINUE_STEPS,
            "packed_output_binary_executed": True,
            "packed_output_words_per_token": final_packed["packed_words_per_token"],
            "packed_core_executed": 0,
            "packed_xnor_executed": 0,
            "speed_superiority_claimed": False,
        },
    }
    checkpoint_payload = {
        "model_state": model.state_dict(),
        "probe_state": probe.state_dict(),
        "core_optimizer_state": core_optimizer.state_dict(),
        "probe_optimizer_state": probe_optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "char2idx": data.char2idx,
        "result": result,
    }
    torch.save(checkpoint_payload, ADAPTED_CHECKPOINT_PATH)
    _atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 21 - 2K TEACHER SCALE + PACKED ROTOR VERDICT")
    print("=" * 118)
    print(
        f"BPC {source_eval['glim_bpc']:.4f}->{final_eval['glim_bpc']:.4f} "
        f"gain={bpc_gain:+.4f} | probe={final_eval['probe_bpc']:.4f}"
    )
    print(
        f"packed repeat4={final_packed['repeat4']:.4f} cycle={final_packed['cycle']:.4f} "
        f"cross6={final_packed['cross6']:.4f} unique={final_packed['unique']:.4f}"
    )
    print(
        f"steps={CONTINUE_STEPS} elapsed={elapsed:.1f}s | packed-output executed=True | "
        "packed-core=0 packed-XNOR=0 speed superiority not claimed"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    print(f"[SAVE] {ADAPTED_CHECKPOINT_PATH}")
    print(f"[RESUME] {RESUME_CHECKPOINT_PATH}")
    return result

# ============================================================
# GLIM3 101 - 100M/200M FULL-EP1 SCALING (single-file tail)
# ============================================================

import argparse
import csv
import gc

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# The embedded GLIM3_21 core above supplies the exact GLIM frame compiler,
# six-bit fixed-word machine, recurrent A/B banks, evaluation, and generation
# helpers.  This experiment replaces only the context-layer formula with the
# registered GLIM3_31 + GLIM3_98 survivor and changes the data horizon.
CODE_VERSION = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"
CORPUS_LIMIT = 200_000_000
VOCAB_LIMIT = 200_000_000
COMMON_VAL_START = 45_000_000
COMMON_VAL_END = 50_000_000
TRACK_DATA_CHARS = (100_000_000, 200_000_000)
TRACK_TRAIN_STRIDE = 8
CHECKPOINT_EVERY = 2_500
MINI_EVAL_EVERY = 5_000
MINI_EVAL_WINDOWS_101 = 1_024
FINAL_EVAL_WINDOWS_101 = 50_000
CONTEXT_EVAL_WINDOWS_101 = 4_096
PREFIX_WINDOWS_101 = 64
PREFIX_KEEP_101 = 32
PREFIX_SCORE_101 = 16
ORDER_WINDOWS_101 = 64
ORDER_KEEP_101 = 32
ORDER_SCORE_101 = 16
SEMANTIC_WINDOWS_101 = 64
SEMANTIC_CONTEXT_101 = 64
SEMANTIC_CONTINUATION_101 = 16
SEMANTIC_MATCH_101 = 2
SEMANTIC_POOL_101 = 200_000
ACTIVE_HORIZONS_101 = (4, 16)
RELATION_SCALE_101 = 1.0 / 8.0
ASSEMBLY_FINAL_SCALE_101 = 1.0 / 8.0
ASSEMBLY_WARMUP_STEPS_101 = 250
MODEL_INIT_SEED_101 = SEED + 101_001
TRAIN_ORDER_SEED_101 = SEED + 101_101
EVAL_SEED_101 = SEED + 101_201
GLIM1_V43B_REFERENCE = {100: 2.7814, 200: 2.6991}

OUTPUT_ROOT_101 = (
    "/content/drive/MyDrive"
    if os.path.isdir("/content/drive/MyDrive")
    else LOCAL_ROOT
)
RESULTS_PATH_101 = os.path.join(
    OUTPUT_ROOT_101, "glim3_101_role_assembly_100m_200m_ep1_results.json"
)
CSV_PATH_101 = os.path.join(
    OUTPUT_ROOT_101, "glim3_101_role_assembly_100m_200m_ep1_scaling.csv"
)
PLOT_PATH_101 = os.path.join(
    OUTPUT_ROOT_101, "glim3_101_role_assembly_100m_200m_ep1_scaling.png"
)


def _atomic_json_dump_101(payload, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _atomic_torch_save_101(payload, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


class DirectXNORRelationLayer101(GLIMBitMeasureLayer):
    """GLIM3_22 relation: bipolar multiplication is exact XNOR."""

    def _horizon_bind(self, current, memory):
        current_sign = hard_sign(current)
        memory_sign = hard_sign(memory)
        bound = torch.empty_like(current_sign)
        for index, rotation in enumerate(HORIZON_ROTATION_STEPS):
            start = index * self.horizon_dim
            end = start + self.horizon_dim
            remembered = torch.roll(
                memory_sign[..., start:end], shifts=rotation, dims=-1
            )
            bound[..., start:end] = current_sign[..., start:end] * remembered
        return bound


class MaskedXNORRelationLayer101(DirectXNORRelationLayer101):
    """Keep the proven short 4/16-token relation lanes only."""

    def __init__(self, dim, active_horizons=ACTIVE_HORIZONS_101):
        super().__init__(dim)
        active_horizons = tuple(active_horizons)
        unknown = sorted(set(active_horizons) - set(TIME_HORIZONS))
        if unknown:
            raise ValueError(f"unknown horizons: {unknown}")
        mask = torch.zeros(dim, dtype=torch.float32)
        for index, horizon in enumerate(TIME_HORIZONS):
            if horizon in active_horizons:
                start = index * self.horizon_dim
                mask[start : start + self.horizon_dim] = 1.0
        self.register_buffer("relation_horizon_mask", mask, persistent=False)

    def _apply_context(self, current, memory):
        updated, read_gate = GLIMBitMeasureLayer._apply_context(
            self, current, memory
        )
        relation = self._horizon_bind(current, memory)
        binary_read = (hard_sign(read_gate - 0.5) + 1.0) * 0.5
        updated = fixed_word(
            updated
            + RELATION_SCALE_101
            * binary_read
            * self.relation_horizon_mask.to(current.dtype)
            * relation
        )
        return updated, read_gate


class RoleSemanticAssemblyLayer101(MaskedXNORRelationLayer101):
    """Preserve current and remembered temporal roles before compression."""

    def __init__(self, dim, active_horizons=ACTIVE_HORIZONS_101):
        super().__init__(dim, active_horizons)
        self.active_indices = tuple(
            index
            for index, horizon in enumerate(TIME_HORIZONS)
            if horizon in active_horizons
        )
        self.active_dim = len(self.active_indices) * self.horizon_dim
        self.role_projection = BitSliceLinear(2 * self.active_dim, self.active_dim)
        self.assembly_scale = 0.0

    def _active_word(self, word):
        return torch.cat(
            [
                word[
                    ...,
                    index * self.horizon_dim : (index + 1) * self.horizon_dim,
                ]
                for index in self.active_indices
            ],
            dim=-1,
        )

    def _scatter_active(self, active, reference):
        message = torch.zeros_like(reference)
        cursor = 0
        for index in self.active_indices:
            start = index * self.horizon_dim
            end = start + self.horizon_dim
            message[..., start:end] = active[
                ..., cursor : cursor + self.horizon_dim
            ]
            cursor += self.horizon_dim
        return message

    def _apply_context(self, current, memory):
        base_updated, read_gate = super()._apply_context(current, memory)
        current_role = hard_sign(self._active_word(current))
        remembered_role = hard_sign(self._active_word(memory))
        source = torch.cat((current_role, remembered_role), dim=-1)
        active_message = self.role_projection(source)
        message = self._scatter_active(active_message, current)
        return fixed_word(
            base_updated + float(self.assembly_scale) * message
        ), read_gate


def _set_assembly_scale_101(model, step):
    fraction = min(1.0, max(0.0, step / ASSEMBLY_WARMUP_STEPS_101))
    scale = ASSEMBLY_FINAL_SCALE_101 * fraction
    layer = model.context_layers[-1]
    if not isinstance(layer, RoleSemanticAssemblyLayer101):
        raise AssertionError("role scale reached the wrong layer")
    layer.assembly_scale = float(scale)
    return float(scale)


def _build_model_101(data):
    torch.manual_seed(MODEL_INIT_SEED_101)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(MODEL_INIT_SEED_101)
    model = GLIMBitWordLM(data.frame_table.to(DEVICE)).to(DEVICE)
    layers = []
    for base_layer in model.context_layers:
        layer = MaskedXNORRelationLayer101(model.dim).to(DEVICE)
        layer.load_state_dict(base_layer.state_dict(), strict=True)
        layers.append(layer)
    model.context_layers = nn.ModuleList(layers)

    base_final = model.context_layers[-1]
    final_layer = RoleSemanticAssemblyLayer101(model.dim).to(DEVICE)
    incompatible = final_layer.load_state_dict(base_final.state_dict(), strict=False)
    expected_missing = {
        "role_projection.weight",
        "role_projection.bias",
    }
    if set(incompatible.missing_keys) != expected_missing:
        raise AssertionError(
            f"unexpected role parameters: {incompatible.missing_keys}"
        )
    if incompatible.unexpected_keys:
        raise AssertionError(
            f"unexpected role state: {incompatible.unexpected_keys}"
        )
    model.context_layers[-1] = final_layer
    _set_assembly_scale_101(model, 0)
    probe = DetachedSemanticProbe(BINARY_DIM, len(data.char2idx)).to(DEVICE)
    return model, probe


def _load_data_101():
    if not os.path.exists(CORPUS_PATH):
        raise FileNotFoundError(f"corpus not found: {CORPUS_PATH}")
    print(f"[101-DATA] reading first {CORPUS_LIMIT:,} chars from {CORPUS_PATH}")
    with open(CORPUS_PATH, "r", encoding="utf-8") as corpus_file:
        text = corpus_file.read(CORPUS_LIMIT)
    if len(text) < CORPUS_LIMIT:
        raise RuntimeError(
            f"corpus too short: {len(text):,} < {CORPUS_LIMIT:,}"
        )

    chars = sorted(set(text[:VOCAB_LIMIT]))
    char2idx = {char: index + 1 for index, char in enumerate(chars)}
    char2idx["<UNK>"] = 0
    idx2char = {index: char for char, index in char2idx.items()}
    text_ids = np.fromiter(
        (char2idx.get(char, 0) for char in text),
        dtype=np.int32,
        count=len(text),
    )
    del text
    val_ids = text_ids[COMMON_VAL_START:COMMON_VAL_END]
    val_starts = np.arange(len(val_ids) - SEQ_LEN, dtype=np.int64)
    frame_table = build_frame_table(idx2char)
    if float((text_ids == 0).mean()) != 0.0:
        raise RuntimeError("fixed 200M vocabulary produced <UNK> inside 200M")
    print(
        f"[101-DATA] vocab={len(char2idx):,} corpus=200M "
        f"common-val=[{COMMON_VAL_START:,},{COMMON_VAL_END:,}) "
        f"val-windows={len(val_starts):,}"
    )
    return DataBundle(
        char2idx=char2idx,
        idx2char=idx2char,
        text_ids=text_ids,
        train_starts=np.empty(0, dtype=np.int64),
        val_ids=val_ids,
        val_starts=val_starts,
        frame_table=frame_table,
        common_val_start=COMMON_VAL_START,
        common_val_end=COMMON_VAL_END,
    )


def _track_view_101(data, data_chars):
    starts = np.arange(
        0,
        data_chars - SEQ_LEN,
        TRACK_TRAIN_STRIDE,
        dtype=np.int64,
    )
    keep = (
        (starts + SEQ_LEN + 1 <= COMMON_VAL_START)
        | (starts >= COMMON_VAL_END)
    )
    starts = starts[keep]
    if np.any(
        (starts < COMMON_VAL_END)
        & (starts + SEQ_LEN + 1 > COMMON_VAL_START)
    ):
        raise AssertionError("training window overlaps common validation")
    expected_seen = data_chars - (COMMON_VAL_END - COMMON_VAL_START)
    print(
        f"[101-TRACK/{data_chars // 1_000_000}M] seen={expected_seen / 1e6:.1f}M "
        f"windows={len(starts):,} batches={math.ceil(len(starts) / BATCH_SIZE):,} "
        "val-overlap=0"
    )
    return DataBundle(
        char2idx=data.char2idx,
        idx2char=data.idx2char,
        text_ids=data.text_ids,
        train_starts=starts,
        val_ids=data.val_ids,
        val_starts=data.val_starts,
        frame_table=data.frame_table,
        common_val_start=data.common_val_start,
        common_val_end=data.common_val_end,
    )


def _prefix_dependency_101(model, data):
    rng = np.random.default_rng(EVAL_SEED_101 + 1)
    indices = rng.choice(
        len(data.val_starts), size=PREFIX_WINDOWS_101, replace=False
    )
    x, y = pack_batch(data.val_starts[indices], data.val_ids)
    swapped = x.clone()
    prefix_end = x.size(1) - PREFIX_KEEP_101
    swapped[:, :prefix_end] = torch.roll(x, shifts=1, dims=0)[:, :prefix_end]
    model.eval()
    with torch.inference_mode(), autocast_ctx():
        full_logits, full_states = model(x, return_states=True)
        swap_logits, swap_states = model(swapped, return_states=True)
    full_ce = raw_cross_entropy(
        full_logits[:, -PREFIX_SCORE_101:], y[:, -PREFIX_SCORE_101:]
    )
    swap_ce = raw_cross_entropy(
        swap_logits[:, -PREFIX_SCORE_101:], y[:, -PREFIX_SCORE_101:]
    )
    return {
        "full_bpc": float(full_ce.item() / math.log(2)),
        "swapped_bpc": float(swap_ce.item() / math.log(2)),
        "prefix_dependency_bpc": float((swap_ce - full_ce).item() / math.log(2)),
        "final_state_hamming": float(
            ((full_states[:, -1] >= 0) != (swap_states[:, -1] >= 0))
            .float()
            .mean()
            .item()
        ),
    }


def _order_dependency_101(model, data):
    rng = np.random.default_rng(EVAL_SEED_101 + 2)
    indices = rng.choice(
        len(data.val_starts), size=ORDER_WINDOWS_101, replace=False
    )
    x, y = pack_batch(data.val_starts[indices], data.val_ids)
    reversed_prefix = x.clone()
    prefix_end = x.size(1) - ORDER_KEEP_101
    reversed_prefix[:, :prefix_end] = torch.flip(x[:, :prefix_end], dims=(1,))
    model.eval()
    with torch.inference_mode(), autocast_ctx():
        full_logits, full_states = model(x, return_states=True)
        reverse_logits, reverse_states = model(reversed_prefix, return_states=True)
    full_ce = raw_cross_entropy(
        full_logits[:, -ORDER_SCORE_101:], y[:, -ORDER_SCORE_101:]
    )
    reverse_ce = raw_cross_entropy(
        reverse_logits[:, -ORDER_SCORE_101:], y[:, -ORDER_SCORE_101:]
    )
    return {
        "full_bpc": float(full_ce.item() / math.log(2)),
        "reversed_bpc": float(reverse_ce.item() / math.log(2)),
        "order_dependency_bpc": float(
            (reverse_ce - full_ce).item() / math.log(2)
        ),
        "final_state_hamming": float(
            ((full_states[:, -1] >= 0) != (reverse_states[:, -1] >= 0))
            .float()
            .mean()
            .item()
        ),
    }


def _build_semantic_pairs_101(data):
    ids = data.val_ids
    needed = SEMANTIC_CONTEXT_101 + SEMANTIC_CONTINUATION_101
    max_start = len(ids) - needed
    rng = np.random.default_rng(EVAL_SEED_101 + 3)
    positions = rng.choice(
        max_start,
        size=min(SEMANTIC_POOL_101, max_start),
        replace=False,
        shuffle=False,
    )
    buckets = {}
    for position in positions:
        key_start = position + SEMANTIC_CONTEXT_101
        key = tuple(
            int(value)
            for value in ids[key_start : key_start + SEMANTIC_MATCH_101]
        )
        bucket = buckets.setdefault(key, [])
        if len(bucket) < 4:
            bucket.append(int(position))
    pairs = []
    for key in sorted(buckets):
        bucket = buckets[key]
        if len(bucket) < 2:
            continue
        true_start = bucket[0]
        true_cont = ids[
            true_start + SEMANTIC_CONTEXT_101 :
            true_start + SEMANTIC_CONTEXT_101 + SEMANTIC_CONTINUATION_101
        ]
        foil_start = None
        for candidate in bucket[1:]:
            foil_cont = ids[
                candidate + SEMANTIC_CONTEXT_101 :
                candidate + SEMANTIC_CONTEXT_101 + SEMANTIC_CONTINUATION_101
            ]
            if not np.array_equal(
                true_cont[SEMANTIC_MATCH_101:], foil_cont[SEMANTIC_MATCH_101:]
            ):
                foil_start = candidate
                break
        if foil_start is None:
            continue
        context = ids[true_start : true_start + SEMANTIC_CONTEXT_101].copy()
        foil_cont = ids[
            foil_start + SEMANTIC_CONTEXT_101 :
            foil_start + SEMANTIC_CONTEXT_101 + SEMANTIC_CONTINUATION_101
        ].copy()
        pairs.append((context, true_cont.copy(), foil_cont))
        if len(pairs) == SEMANTIC_WINDOWS_101:
            break
    if len(pairs) != SEMANTIC_WINDOWS_101:
        raise RuntimeError(
            f"only built {len(pairs)} semantic pairs; expected {SEMANTIC_WINDOWS_101}"
        )
    contexts = np.stack([pair[0] for pair in pairs])
    true_cont = np.stack([pair[1] for pair in pairs])
    foil_cont = np.stack([pair[2] for pair in pairs])
    return {
        "true_inputs": np.concatenate((contexts, true_cont[:, :-1]), axis=1),
        "true_targets": true_cont,
        "foil_inputs": np.concatenate((contexts, foil_cont[:, :-1]), axis=1),
        "foil_targets": foil_cont,
    }


def _continuation_bpc_101(model, inputs, targets):
    x = torch.as_tensor(inputs, device=DEVICE, dtype=torch.long)
    y = torch.as_tensor(targets, device=DEVICE, dtype=torch.long)
    score_start = SEMANTIC_CONTEXT_101 - 1 + SEMANTIC_MATCH_101
    score_end = SEMANTIC_CONTEXT_101 - 1 + SEMANTIC_CONTINUATION_101
    with torch.inference_mode(), autocast_ctx():
        logits = model(x)
    losses = F.cross_entropy(
        logits[:, score_start:score_end].float().reshape(-1, logits.size(-1)),
        y[:, SEMANTIC_MATCH_101:].reshape(-1),
        reduction="none",
    ).reshape(y.size(0), -1)
    return losses.mean(dim=1) / math.log(2)


def _semantic_metric_101(model, pairs):
    model.eval()
    true_bpc = _continuation_bpc_101(
        model, pairs["true_inputs"], pairs["true_targets"]
    )
    foil_bpc = _continuation_bpc_101(
        model, pairs["foil_inputs"], pairs["foil_targets"]
    )
    margin = foil_bpc - true_bpc
    return {
        "true_bpc": float(true_bpc.mean().item()),
        "foil_bpc": float(foil_bpc.mean().item()),
        "margin_bpc": float(margin.mean().item()),
        "true_preferred_rate": float((margin > 0).float().mean().item()),
    }


def _sample_next_101(logits, generator, temperature, top_k):
    scores = logits.float().clone()
    scores[..., 0] = -torch.inf
    scores = scores / temperature
    values, indices = torch.topk(scores, k=min(top_k, scores.size(-1)), dim=-1)
    probabilities = torch.softmax(values, dim=-1)
    selected = torch.multinomial(probabilities, 1, generator=generator)
    return indices.gather(-1, selected).squeeze(-1)


def _generate_101(model, prompt, data, greedy, temperature, top_k, seed):
    model.eval()
    ids = [data.char2idx.get(char, 0) for char in prompt]
    recurrent = None
    logits = None
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)
    with torch.inference_mode():
        for token_id in ids:
            token = torch.tensor([token_id], device=DEVICE)
            with autocast_ctx():
                logits, recurrent, _ = model.step_token(token, recurrent)
        generated = list(prompt)
        for _ in range(GEN_MAX_NEW_TOKENS):
            if greedy:
                scores = logits.float().clone()
                scores[..., 0] = -torch.inf
                next_id = int(scores.argmax(dim=-1).item())
            else:
                next_id = int(
                    _sample_next_101(
                        logits, generator, temperature, top_k
                    ).item()
                )
            generated.append(data.idx2char.get(next_id, ""))
            token = torch.tensor([next_id], device=DEVICE)
            with autocast_ctx():
                logits, recurrent, _ = model.step_token(token, recurrent)
    return "".join(generated)


def _generation_suite_101(model, data, label):
    registered = {}
    sample_continuations = []
    for prompt_index, prompt in enumerate(PROMPTS):
        greedy = _generate_101(
            model, prompt, data, True, 0.85, 40, GEN_SEED + prompt_index
        )
        sample = _generate_101(
            model, prompt, data, False, 0.85, 40, GEN_SEED + prompt_index
        )
        registered[prompt] = {
            "glim": {"greedy": greedy, "sample": sample}
        }
        sample_continuations.append(sample[len(prompt):])
        print(f"[101-GEN/{label}/greedy] {greedy}")
        print(f"[101-GEN/{label}/sample-T0.85-K40] {sample}")
    greedy_metrics = generation_collapse_metrics(registered)
    sample_metrics = {
        "repeat4": float(np.mean([repeat4(text) for text in sample_continuations])),
        "cycle": float(
            np.mean([suffix_cycle_ratio(text) for text in sample_continuations])
        ),
        "unique": float(
            np.mean([unique_char_ratio(text) for text in sample_continuations])
        ),
        "cross6": pairwise_ngram_jaccard(sample_continuations, width=6),
    }

    sweep = {}
    for temperature, top_k in ((0.70, 20), (1.00, 80)):
        key = f"T{temperature:.2f}_K{top_k}"
        texts = []
        for prompt_index, prompt in enumerate(PROMPTS):
            text = _generate_101(
                model,
                prompt,
                data,
                False,
                temperature,
                top_k,
                GEN_SEED + 100 * top_k + prompt_index,
            )
            texts.append(text)
            print(f"[101-GEN/{label}/sample-{key}] {text}")
        sweep[key] = texts
    return {
        "registered_temperature": 0.85,
        "registered_top_k": 40,
        "runs": registered,
        "greedy_metrics": greedy_metrics,
        "sample_metrics": sample_metrics,
        "diagnostic_sampling_sweep": sweep,
        "sampling_claim_boundary": "decoding diagnostic only; not model improvement",
    }


def _measure_final_101(model, probe, data, semantic_pairs, data_m):
    print(f"[101-EVAL/{data_m}M] fixed 50,000-window common validation")
    full = evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        FINAL_EVAL_WINDOWS_101,
        EVAL_SEED_101,
        context_mode="full",
    )
    last_only = evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        CONTEXT_EVAL_WINDOWS_101,
        EVAL_SEED_101 + 10,
        context_mode="last_only",
    )
    prefix = _prefix_dependency_101(model, data)
    order = _order_dependency_101(model, data)
    semantic = _semantic_metric_101(model, semantic_pairs)
    generation = _generation_suite_101(model, data, f"{data_m}M-final")
    prototypes = prototype_metrics(model)
    efficiency = efficiency_summary(model, probe, len(data.char2idx))
    # The phase arbiter exists in the historical class schema but GLIM3_101
    # never calls step_token_phase or applies phase logits. Exclude that dead
    # path from runtime accounting instead of charging an unused mechanism.
    inactive_phase_xnor = int(efficiency["phase_xnor_eligible_ops_per_token"])
    efficiency["phase_xnor_eligible_ops_per_token"] = 0
    efficiency["phase_boolean_ops_per_token"] = 0
    efficiency["phase_cache_bits"] = 0
    efficiency["total_cache_bits"] = int(efficiency["context_cache_bits"])
    efficiency["total_cache_bytes"] = int(
        math.ceil(efficiency["context_cache_bits"] / 8)
    )
    efficiency["xnor_eligible_ops_per_token"] = int(
        efficiency["xnor_eligible_ops_per_token"] - inactive_phase_xnor
    )
    efficiency["inactive_phase_xnor_excluded_per_token"] = inactive_phase_xnor
    efficiency.update(
        {
            "short_relation_xnor_eligible_per_token": int(
                N_CONTEXT_LAYERS * 2 * (BINARY_DIM // len(TIME_HORIZONS))
            ),
            "role_assembly_xnor_eligible_per_token": int(2 * 256 * 256),
            "actual_packed_relation_xnor": 0,
            "actual_packed_assembly_xnor": 0,
            "actual_packed_core_xnor": 0,
        }
    )
    return {
        "validation": full,
        "last_only_validation": last_only,
        "context_gain_bpc": float(
            last_only["glim_bpc"] - full["glim_bpc"]
        ),
        "prefix_dependency": prefix,
        "order_dependency": order,
        "semantic_continuation": semantic,
        "generation": generation,
        "prototypes": prototypes,
        "efficiency": efficiency,
    }


def _resume_path_101(data_m):
    return os.path.join(OUTPUT_ROOT_101, f"glim3_101_{data_m}m_ep1_resume.pt")


def _final_path_101(data_m):
    return os.path.join(OUTPUT_ROOT_101, f"glim3_101_{data_m}m_ep1_final.pt")


def _train_track_101(data, data_chars, semantic_pairs):
    data_m = data_chars // 1_000_000
    track = _track_view_101(data, data_chars)
    total_steps = math.ceil(len(track.train_starts) / BATCH_SIZE)
    final_path = _final_path_101(data_m)
    resume_path = _resume_path_101(data_m)

    if os.path.exists(final_path):
        payload = _torch_load_checkpoint(final_path)
        if (
            payload.get("code_version") == CODE_VERSION
            and payload.get("complete") is True
            and int(payload.get("data_m", -1)) == data_m
        ):
            print(f"[101-RESUME/{data_m}M] complete checkpoint found; skipping train")
            return payload["track_result"]

    model, probe = _build_model_101(track)
    initial_digest = _module_digest(model, probe)
    core_optimizer = torch.optim.AdamW(
        model.parameters(), lr=CORE_LR, weight_decay=0.01
    )
    probe_optimizer = torch.optim.AdamW(
        probe.parameters(), lr=PROBE_LR, weight_decay=0.01
    )
    core_scheduler = torch.optim.lr_scheduler.LambdaLR(
        core_optimizer, make_lr_lambda(total_steps)
    )
    probe_scheduler = torch.optim.lr_scheduler.LambdaLR(
        probe_optimizer, make_lr_lambda(total_steps)
    )
    scaler = (
        torch.amp.GradScaler("cuda", enabled=USE_SCALER)
        if USE_SCALER
        else None
    )
    completed_steps = 0
    history = []
    mini_curve = []
    loss_sum = 0.0
    loss_count = 0

    if os.path.exists(resume_path):
        payload = _torch_load_checkpoint(resume_path)
        if payload.get("code_version") != CODE_VERSION:
            raise AssertionError("resume checkpoint code version mismatch")
        if int(payload.get("data_m", -1)) != data_m:
            raise AssertionError("resume checkpoint data track mismatch")
        if payload.get("initial_digest") != initial_digest:
            raise AssertionError("resume checkpoint initial template mismatch")
        model.load_state_dict(payload["model_state"], strict=True)
        probe.load_state_dict(payload["probe_state"], strict=True)
        core_optimizer.load_state_dict(payload["core_optimizer_state"])
        probe_optimizer.load_state_dict(payload["probe_optimizer_state"])
        core_scheduler.load_state_dict(payload["core_scheduler_state"])
        probe_scheduler.load_state_dict(payload["probe_scheduler_state"])
        if scaler is not None and payload.get("scaler_state") is not None:
            scaler.load_state_dict(payload["scaler_state"])
        completed_steps = int(payload["completed_steps"])
        history = payload.get("history", [])
        mini_curve = payload.get("mini_curve", [])
        loss_sum = float(payload.get("loss_sum", 0.0))
        loss_count = int(payload.get("loss_count", 0))
        print(
            f"[101-RESUME/{data_m}M] step={completed_steps}/{total_steps} "
            f"path={resume_path}"
        )

    shuffled = track.train_starts.copy()
    np.random.default_rng(TRAIN_ORDER_SEED_101).shuffle(shuffled)
    _set_assembly_scale_101(model, max(completed_steps, 1))
    model.train()
    probe.train()
    started = time.perf_counter()
    start_wall = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for step in range(completed_steps + 1, total_steps + 1):
        offset = (step - 1) * BATCH_SIZE
        starts = shuffled[offset : offset + BATCH_SIZE]
        x, y = pack_batch(starts, track.text_ids)
        scale = _set_assembly_scale_101(model, step)
        core_optimizer.zero_grad(set_to_none=True)
        probe_optimizer.zero_grad(set_to_none=True)
        with autocast_ctx():
            logits, states = model(x, return_states=True)
            core_loss = training_cross_entropy(logits, y)
            probe_states = states[:, PROBE_STRIDE - 1 :: PROBE_STRIDE]
            probe_targets = y[:, PROBE_STRIDE - 1 :: PROBE_STRIDE]
            probe_logits = probe(probe_states)
            probe_loss = training_cross_entropy(probe_logits, probe_targets)
            total_loss = core_loss + probe_loss
        if not torch.isfinite(total_loss).item():
            raise FloatingPointError(f"{data_m}M non-finite loss at step {step}")
        if USE_SCALER:
            scaler.scale(total_loss).backward()
            scaler.unscale_(core_optimizer)
            scaler.unscale_(probe_optimizer)
            core_grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), MAX_GRAD_NORM
            )
            probe_grad = torch.nn.utils.clip_grad_norm_(
                probe.parameters(), MAX_GRAD_NORM
            )
            scaler.step(core_optimizer)
            scaler.step(probe_optimizer)
            scaler.update()
        else:
            total_loss.backward()
            core_grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), MAX_GRAD_NORM
            )
            probe_grad = torch.nn.utils.clip_grad_norm_(
                probe.parameters(), MAX_GRAD_NORM
            )
            core_optimizer.step()
            probe_optimizer.step()
        core_scheduler.step()
        probe_scheduler.step()
        clamp_binary_latents(model)
        loss_sum += float(core_loss.item())
        loss_count += 1

        if step == 1 or step % 100 == 0:
            elapsed = time.perf_counter() - started
            processed = step - completed_steps
            rate = processed / max(elapsed, 1e-6)
            eta = (total_steps - step) / max(rate, 1e-6) / 60
            record = {
                "step": step,
                "core_loss": float(core_loss.item()),
                "probe_loss": float(probe_loss.item()),
                "core_grad": float(core_grad),
                "probe_grad": float(probe_grad),
                "lr": float(core_optimizer.param_groups[0]["lr"]),
                "assembly_scale": scale,
            }
            history.append(record)
            print(
                f"[101-TRAIN/{data_m}M] {step:,}/{total_steps:,} "
                f"core={record['core_loss']:.4f} probe={record['probe_loss']:.4f} "
                f"grad={record['core_grad']:.3f} lr={record['lr']:.2e} "
                f"ETA={eta:.1f}m"
            )

        if step % MINI_EVAL_EVERY == 0:
            model.eval()
            probe.eval()
            mini = evaluate(
                model,
                probe,
                track.val_starts,
                track.val_ids,
                MINI_EVAL_WINDOWS_101,
                EVAL_SEED_101,
            )
            mini_curve.append(
                {
                    "step": step,
                    "glim_bpc": mini["glim_bpc"],
                    "probe_bpc": mini["probe_bpc"],
                    "frame_bit_accuracy": mini["frame_bit_accuracy"],
                }
            )
            print(
                f"[101-MINI/{data_m}M] step={step:,} "
                f"BPC={mini['glim_bpc']:.4f} probe={mini['probe_bpc']:.4f} "
                f"frame-bit={mini['frame_bit_accuracy']:.4f}"
            )
            model.train()
            probe.train()

        if step % CHECKPOINT_EVERY == 0 and step < total_steps:
            resume_payload = {
                "code_version": CODE_VERSION,
                "complete": False,
                "data_m": data_m,
                "completed_steps": step,
                "total_steps": total_steps,
                "initial_digest": initial_digest,
                "model_state": model.state_dict(),
                "probe_state": probe.state_dict(),
                "core_optimizer_state": core_optimizer.state_dict(),
                "probe_optimizer_state": probe_optimizer.state_dict(),
                "core_scheduler_state": core_scheduler.state_dict(),
                "probe_scheduler_state": probe_scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if scaler is not None else None,
                "history": history,
                "mini_curve": mini_curve,
                "loss_sum": loss_sum,
                "loss_count": loss_count,
            }
            _atomic_torch_save_101(resume_payload, resume_path)
            print(f"[101-SAVE/{data_m}M] resume step={step:,} -> {resume_path}")

    del shuffled
    model.eval()
    probe.eval()
    final = _measure_final_101(model, probe, track, semantic_pairs, data_m)
    elapsed_total = time.perf_counter() - started
    steps_this_run = total_steps - completed_steps
    tokens_this_run = steps_this_run * BATCH_SIZE * SEQ_LEN
    peak_gib = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    result = {
        "data_m": data_m,
        "seen_m": (data_chars - (COMMON_VAL_END - COMMON_VAL_START)) / 1e6,
        "train_windows": int(len(track.train_starts)),
        "steps": int(total_steps),
        "epochs": 1,
        "train_stride": TRACK_TRAIN_STRIDE,
        "batch_size": BATCH_SIZE,
        "seq_len": SEQ_LEN,
        "initial_digest": initial_digest,
        "mean_smoothed_train_loss": float(loss_sum / max(loss_count, 1)),
        "history": history,
        "mini_curve": mini_curve,
        "final": final,
        "runtime": {
            "elapsed_seconds_this_run": float(elapsed_total),
            "wall_start_unix": float(start_wall),
            "train_tokens_per_second_this_run": float(
                tokens_this_run / max(elapsed_total, 1e-6)
            ),
            "peak_cuda_gib": float(peak_gib),
        },
    }
    final_payload = {
        "code_version": CODE_VERSION,
        "complete": True,
        "data_m": data_m,
        "initial_digest": initial_digest,
        "model_state": model.state_dict(),
        "probe_state": probe.state_dict(),
        "core_optimizer_state": core_optimizer.state_dict(),
        "probe_optimizer_state": probe_optimizer.state_dict(),
        "core_scheduler_state": core_scheduler.state_dict(),
        "probe_scheduler_state": probe_scheduler.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "char2idx": track.char2idx,
        "track_result": result,
    }
    _atomic_torch_save_101(final_payload, final_path)
    if os.path.exists(resume_path):
        os.remove(resume_path)
    print(f"[101-SAVE/{data_m}M] final -> {final_path}")
    del model, probe, core_optimizer, probe_optimizer, core_scheduler, probe_scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _write_scaling_outputs_101(tracks):
    ordered = [tracks[str(data_m)] for data_m in (100, 200)]
    with open(CSV_PATH_101, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "model",
                "data_m",
                "bpc",
                "semantic_margin",
                "prefix_dependency",
                "order_dependency",
                "repeat4",
                "frame_bit_accuracy",
            ]
        )
        for track in ordered:
            final = track["final"]
            writer.writerow(
                [
                    "GLIM3_101",
                    track["data_m"],
                    final["validation"]["glim_bpc"],
                    final["semantic_continuation"]["margin_bpc"],
                    final["prefix_dependency"]["prefix_dependency_bpc"],
                    final["order_dependency"]["order_dependency_bpc"],
                    final["generation"]["greedy_metrics"]["repeat4"],
                    final["validation"]["frame_bit_accuracy"],
                ]
            )
        for data_m, bpc in GLIM1_V43B_REFERENCE.items():
            writer.writerow(["GLIM1_v43b", data_m, bpc, "", "", "", "", ""])

    if plt is None:
        print("[101-PLOT] matplotlib unavailable; CSV saved instead")
        return
    data = np.asarray([100, 200], dtype=np.float64)
    glim3_bpc = np.asarray(
        [track["final"]["validation"]["glim_bpc"] for track in ordered]
    )
    glim1_bpc = np.asarray([GLIM1_V43B_REFERENCE[int(x)] for x in data])
    semantic = np.asarray(
        [track["final"]["semantic_continuation"]["margin_bpc"] for track in ordered]
    )
    prefix = np.asarray(
        [track["final"]["prefix_dependency"]["prefix_dependency_bpc"] for track in ordered]
    )
    order = np.asarray(
        [track["final"]["order_dependency"]["order_dependency_bpc"] for track in ordered]
    )
    repeat = np.asarray(
        [track["final"]["generation"]["greedy_metrics"]["repeat4"] for track in ordered]
    )
    frame_bit = np.asarray(
        [track["final"]["validation"]["frame_bit_accuracy"] for track in ordered]
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(data, glim3_bpc, "o-", linewidth=2, label="GLIM3 role assembly")
    axes[0, 0].plot(data, glim1_bpc, "s--", linewidth=2, label="GLIM1 v43b")
    axes[0, 0].set_xscale("log", base=2)
    axes[0, 0].set_xticks(data, ["100M", "200M"])
    axes[0, 0].set_xlabel("Training data")
    axes[0, 0].set_ylabel("Validation BPC (lower is better)")
    axes[0, 0].set_title("Matched EP1 data scaling")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(data, semantic, "o-", label="semantic margin")
    axes[0, 1].plot(data, prefix, "s-", label="prefix dependency")
    axes[0, 1].plot(data, order, "^-", label="order dependency")
    axes[0, 1].axhline(0.0, color="black", linewidth=1)
    axes[0, 1].set_xscale("log", base=2)
    axes[0, 1].set_xticks(data, ["100M", "200M"])
    axes[0, 1].set_title("Semantic and causal structure")
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].legend()

    axes[1, 0].plot(data, repeat, "o-", color="#DB3A34", label="greedy repeat4")
    axes[1, 0].set_xscale("log", base=2)
    axes[1, 0].set_xticks(data, ["100M", "200M"])
    axes[1, 0].set_ylabel("Repeat4 (lower is better)", color="#DB3A34")
    axes[1, 0].tick_params(axis="y", labelcolor="#DB3A34")
    twin = axes[1, 0].twinx()
    twin.plot(data, frame_bit, "s--", color="#177E89", label="frame-bit accuracy")
    twin.set_ylabel("Frame-bit accuracy", color="#177E89")
    twin.tick_params(axis="y", labelcolor="#177E89")
    axes[1, 0].set_title("Generation stability and frame accuracy")
    axes[1, 0].grid(alpha=0.3)

    colors = ["#177E89", "#DB3A34"]
    axes[1, 1].bar(["100M", "200M"], glim3_bpc - glim1_bpc, color=colors)
    axes[1, 1].axhline(0.0, color="black", linewidth=1)
    axes[1, 1].set_ylabel("GLIM3 BPC - GLIM1 BPC")
    axes[1, 1].set_title("Remaining quality gap")
    axes[1, 1].grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(PLOT_PATH_101, dpi=180, bbox_inches="tight")
    print(f"[101-PLOT] {PLOT_PATH_101}")
    try:
        from IPython.display import display

        display(figure)
    except Exception:
        pass
    plt.close(figure)


def _finalize_101(track_results):
    t100 = track_results["100"]
    t200 = track_results["200"]
    b100 = t100["final"]["validation"]["glim_bpc"]
    b200 = t200["final"]["validation"]["glim_bpc"]
    semantic100 = t100["final"]["semantic_continuation"]["margin_bpc"]
    semantic200 = t200["final"]["semantic_continuation"]["margin_bpc"]
    repeat100 = t100["final"]["generation"]["greedy_metrics"]["repeat4"]
    repeat200 = t200["final"]["generation"]["greedy_metrics"]["repeat4"]
    deltas = {
        "bpc_200m_minus_100m": float(b200 - b100),
        "semantic_margin_200m_minus_100m": float(semantic200 - semantic100),
        "repeat4_200m_minus_100m": float(repeat200 - repeat100),
        "glim3_minus_glim1_bpc_100m": float(
            b100 - GLIM1_V43B_REFERENCE[100]
        ),
        "glim3_minus_glim1_bpc_200m": float(
            b200 - GLIM1_V43B_REFERENCE[200]
        ),
    }
    gates = {
        "bpc_scales_with_data": deltas["bpc_200m_minus_100m"] <= -0.010,
        "semantic_non_regression": (
            deltas["semantic_margin_200m_minus_100m"] >= -0.005
        ),
        "prefix_positive_100m": (
            t100["final"]["prefix_dependency"]["prefix_dependency_bpc"] > 0
        ),
        "prefix_positive_200m": (
            t200["final"]["prefix_dependency"]["prefix_dependency_bpc"] > 0
        ),
        "repeat_resistant_100m": repeat100 <= 0.020,
        "repeat_resistant_200m": repeat200 <= 0.020,
    }
    verdict = (
        "FULL_EP1_ROLE_ASSEMBLY_SCALING_PASS"
        if all(gates.values())
        else "FULL_EP1_ROLE_ASSEMBLY_SCALING_MIXED"
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Train the current GLIM3 role-assembly survivor from identical fresh "
            "initialization for full 100M and 200M EP1 tracks and compare against "
            "GLIM1 v43b on the same data horizons."
        ),
        "protocol": {
            "independent_fresh_initialization": True,
            "identical_initial_digest": (
                t100["initial_digest"] == t200["initial_digest"]
            ),
            "fixed_vocab_chars": VOCAB_LIMIT,
            "common_validation_chars": [COMMON_VAL_START, COMMON_VAL_END],
            "validation_overlap_with_training": 0,
            "epochs": 1,
            "train_stride": TRACK_TRAIN_STRIDE,
            "batch_size": BATCH_SIZE,
            "seq_len": SEQ_LEN,
            "core_lr": CORE_LR,
            "role_assembly_warmup_steps": ASSEMBLY_WARMUP_STEPS_101,
            "role_assembly_final_scale": ASSEMBLY_FINAL_SCALE_101,
        },
        "tracks": track_results,
        "glim1_v43b_reference": GLIM1_V43B_REFERENCE,
        "deltas": deltas,
        "gates": gates,
        "verdict": verdict,
        "claims": {
            "external_pretrained_model_used": False,
            "glim_frame_input_output_preserved": True,
            "backpropagation_used": True,
            "float_ste_training_scaffold_used": True,
            "actual_packed_core_xnor": 0,
            "speed_or_energy_superiority_claimed": False,
            "sampling_sweep_is_model_improvement": False,
        },
        "artifacts": {
            "results": RESULTS_PATH_101,
            "csv": CSV_PATH_101,
            "plot": PLOT_PATH_101,
            "checkpoint_100m": _final_path_101(100),
            "checkpoint_200m": _final_path_101(200),
        },
    }
    _atomic_json_dump_101(result, RESULTS_PATH_101)
    _write_scaling_outputs_101(track_results)

    print("\n" + "=" * 132)
    print("GLIM3 101 - ROLE ASSEMBLY FULL 100M/200M EP1 SCALING VERDICT")
    print("=" * 132)
    print(
        "Model         DataM      BPC   ProbeBPC   SemMargin   Prefix   Order   "
        "Repeat4  FrameBit  ContextGain"
    )
    print("-" * 132)
    for data_m in (100, 200):
        track = track_results[str(data_m)]
        final = track["final"]
        print(
            f"GLIM3_101    {data_m:5d}  "
            f"{final['validation']['glim_bpc']:7.4f}  "
            f"{final['validation']['probe_bpc']:8.4f}  "
            f"{final['semantic_continuation']['margin_bpc']:+9.4f}  "
            f"{final['prefix_dependency']['prefix_dependency_bpc']:+7.4f}  "
            f"{final['order_dependency']['order_dependency_bpc']:+7.4f}  "
            f"{final['generation']['greedy_metrics']['repeat4']:7.4f}  "
            f"{final['validation']['frame_bit_accuracy']:8.4f}  "
            f"{final['context_gain_bpc']:+11.4f}"
        )
        print(
            f"GLIM1_v43b  {data_m:5d}  "
            f"{GLIM1_V43B_REFERENCE[data_m]:7.4f}"
        )
    print("-" * 132)
    print(
        f"GLIM3 100->200 BPC delta={deltas['bpc_200m_minus_100m']:+.4f} | "
        f"semantic delta={deltas['semantic_margin_200m_minus_100m']:+.4f} | "
        f"GLIM1 gaps 100M={deltas['glim3_minus_glim1_bpc_100m']:+.4f} "
        f"200M={deltas['glim3_minus_glim1_bpc_200m']:+.4f}"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print("[CLAIM] packed core/XNOR executed=0; float/STE BP training scaffold")
    print(f"[SAVE] {RESULTS_PATH_101}")
    print(f"[SAVE] {CSV_PATH_101}")
    print(f"[SAVE] {PLOT_PATH_101}")
    return result


def _self_test_101():
    chars = ["가", "나", "다", " ", "."]
    char2idx = {char: index + 1 for index, char in enumerate(chars)}
    char2idx["<UNK>"] = 0
    idx2char = {index: char for char, index in char2idx.items()}
    table = build_frame_table(idx2char)
    data = DataBundle(
        char2idx=char2idx,
        idx2char=idx2char,
        text_ids=np.asarray([1, 2, 3, 4, 5] * 100, dtype=np.int32),
        train_starts=np.arange(64, dtype=np.int64),
        val_ids=np.asarray([1, 2, 3, 4, 5] * 100, dtype=np.int32),
        val_starts=np.arange(64, dtype=np.int64),
        frame_table=table,
        common_val_start=0,
        common_val_end=500,
    )
    model, probe = _build_model_101(data)
    _set_assembly_scale_101(model, ASSEMBLY_WARMUP_STEPS_101)
    verify_binary_invariants(model, len(char2idx))
    first_digest = _module_digest(model, probe)
    second_model, second_probe = _build_model_101(data)
    _set_assembly_scale_101(second_model, ASSEMBLY_WARMUP_STEPS_101)
    second_digest = _module_digest(second_model, second_probe)
    if first_digest != second_digest:
        raise AssertionError("100M/200M initial templates are not deterministic")
    del second_model, second_probe

    model.train()
    probe.train()
    x, y = pack_batch(np.asarray([0, 5], dtype=np.int64), data.text_ids)
    with autocast_ctx():
        logits, states = model(x, return_states=True)
        core_loss = training_cross_entropy(logits, y)
        probe_logits = probe(states[:, PROBE_STRIDE - 1 :: PROBE_STRIDE])
        probe_loss = training_cross_entropy(
            probe_logits, y[:, PROBE_STRIDE - 1 :: PROBE_STRIDE]
        )
        loss = core_loss + probe_loss
    loss.backward()
    gradient = model.context_layers[-1].role_projection.weight.grad
    if gradient is None or not torch.isfinite(gradient).all().item():
        raise AssertionError("role assembly did not receive a finite training gradient")
    if float(gradient.abs().sum().item()) == 0.0:
        raise AssertionError("role assembly received a zero training gradient")
    print(
        "[101-SELF-TEST] full/step, deterministic twin init, and backward PASS "
        f"loss={loss.item():.4f} role-grad={gradient.norm().item():.4f}"
    )


def main_101():
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--tracks",
        default="100,200",
        help="comma-separated tracks; default 100,200",
    )
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    if args.self_test:
        _self_test_101()
        return

    requested = tuple(int(value) for value in args.tracks.split(","))
    if requested != (100, 200):
        raise ValueError("registered comparison requires --tracks 100,200")
    print(f"[DEVICE] {DEVICE} AMP={USE_AMP} dtype={AMP_DTYPE}")
    print(
        "[MODE] independent fresh GLIM3 role-assembly tracks; "
        "100M and 200M full EP1"
    )
    print(
        f"[PLAN] seq={SEQ_LEN} batch={BATCH_SIZE} stride={TRACK_TRAIN_STRIDE} "
        f"LR={CORE_LR:.1e} val=[{COMMON_VAL_START:,},{COMMON_VAL_END:,})"
    )
    data = _load_data_101()
    semantic_pairs = _build_semantic_pairs_101(data)

    # Verify the exact active algebra once before the expensive tracks.
    verify_model, verify_probe = _build_model_101(data)
    _set_assembly_scale_101(verify_model, ASSEMBLY_WARMUP_STEPS_101)
    verify_binary_invariants(verify_model, len(data.char2idx))
    registered_digest = _module_digest(verify_model, verify_probe)
    print(f"[101-INIT] shared template digest={registered_digest}")
    del verify_model, verify_probe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tracks = {}
    for data_m in requested:
        track = _train_track_101(data, data_m * 1_000_000, semantic_pairs)
        if track["initial_digest"] != registered_digest:
            raise AssertionError(f"{data_m}M did not use the shared initialization")
        tracks[str(data_m)] = track
        partial = {
            "code_version": CODE_VERSION,
            "status": "RUNNING" if len(tracks) < len(requested) else "MEASURED",
            "tracks": tracks,
        }
        _atomic_json_dump_101(partial, RESULTS_PATH_101)
    _finalize_101(tracks)


if False and __name__ == "__main__":
    # Kept as the exact embedded GLIM3_101 source. GLIM3_601 has its own
    # entrypoint below.
    main_101()


# ============================================================
# GLIM3 601 - binary next-concept continual-pretraining scout
# ============================================================
#
# A: completed GLIM3_101 100M binary checkpoint, ordinary NTP continuation.
# B: the identical checkpoint plus a binary next-concept path.
#
# The added path has no float Transformer, GRU, embedding, or continuous VQ.
# Its forward algebra is built from the same GLIM3_101 operators:
#   - six-bit fixed words,
#   - one-bit BitSliceLinear weights,
#   - hard binary codebooks,
#   - XNOR-equivalent inner products,
#   - a 48-bit product-code identity (8 banks x 6 address bits), and
#   - the original GLIM-frame associative output register.
# Float shadow weights, STE gradients, cross entropy, and AdamW are training
# scaffolding, exactly as in GLIM3_101. They are not inference operators.
# ============================================================

import copy
import sys
from types import SimpleNamespace


CODE_VERSION_601 = "GLIM3_601_BINARY_NEXT_CONCEPT_101_CONTINUAL_V1"
SOURCE_VERSION_601 = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"

SCOUT_STEPS_601 = 2_000
SCOUT_BATCH_601 = 32
SCOUT_LR_601 = 1.0e-4
SCOUT_NEW_LR_MULT_601 = 4.0
SCOUT_WARMUP_601 = 100
SCOUT_MIN_LR_RATIO_601 = 0.10
SCOUT_WEIGHT_DECAY_601 = 0.01
SCOUT_MAX_GRAD_NORM_601 = 1.0
SCOUT_SEED_601 = 601_101

TRAIN_END_601 = 45_000_000
VAL_START_601 = 45_000_000
VAL_END_601 = 50_000_000
PROBE_WINDOWS_601 = 64
MILESTONE_WINDOWS_601 = 256
BPC_EVERY_601 = 100
GEN_EVERY_601 = 500
GEN_NEW_601 = 80

CHUNK_SIZE_601 = 4
CONCEPT_DIM_601 = 128
CONCEPT_BANKS_601 = 8
CONCEPT_CODES_601 = 64
CONCEPT_ADDRESS_BITS_601 = 6
NCP_WEIGHT_601 = 0.25
VQ_WEIGHT_601 = 0.10
BALANCE_WEIGHT_601 = 0.01
COMMITMENT_WEIGHT_601 = 0.25
FEEDBACK_SCALE_601 = 1.0 / 8.0
FEEDBACK_WARMUP_601 = 250

PROMPTS_601 = (
    "오늘 연구실에서 우리는",
    "인공지능이 긴 문맥을 기억하려면",
    "사랑이란",
)

if os.path.isdir("/content/drive/MyDrive"):
    OUTPUT_ROOT_601 = "/content/drive/MyDrive/GLIM3_601"
    DEFAULT_SOURCE_601 = "/content/drive/MyDrive/glim3_101_100m_ep1_final.pt"
else:
    OUTPUT_ROOT_601 = os.path.join(LOCAL_ROOT, "GLIM3_601")
    DEFAULT_SOURCE_601 = os.path.join(LOCAL_ROOT, "glim3_101_100m_ep1_final.pt")

DEFAULT_RESULTS_601 = os.path.join(OUTPUT_ROOT_601, "glim3_601_results.json")


class BinaryProductCodebook601(nn.Module):
    """Hard binary product codebook with categorical next-code prediction."""

    def __init__(self, concept_dim, banks, codes, commitment_weight):
        super().__init__()
        if concept_dim % banks != 0:
            raise ValueError("concept_dim must divide evenly across banks")
        if codes <= 1 or codes & (codes - 1):
            raise ValueError("codes must be a power of two")
        self.concept_dim = int(concept_dim)
        self.banks = int(banks)
        self.codes = int(codes)
        self.bank_dim = concept_dim // banks
        self.commitment_weight = float(commitment_weight)
        self.divisor = power_of_two_divisor(self.bank_dim)
        self.bit_shadow = nn.Parameter(
            torch.empty(self.banks, self.codes, self.bank_dim)
        )
        nn.init.uniform_(
            self.bit_shadow,
            -1.0 / math.sqrt(self.bank_dim),
            1.0 / math.sqrt(self.bank_dim),
        )

    def binary_books(self):
        return hard_sign(self.bit_shadow)

    def _segments(self, words):
        if words.size(-1) != self.concept_dim:
            raise ValueError("wrong concept word width")
        return words.unflatten(-1, (self.banks, self.bank_dim))

    def _scores(self, words):
        word_bits = hard_sign(self._segments(words))
        books = self.binary_books()
        scores = torch.einsum("...bd,bcd->...bc", word_bits, books)
        return scores / self.divisor, word_bits, books

    @staticmethod
    def _select(books, indices):
        bank_shape = [1] * (indices.ndim - 1) + [books.size(0)]
        bank_ids = torch.arange(
            books.size(0), device=indices.device, dtype=torch.long
        ).view(*bank_shape)
        bank_ids = bank_ids.expand_as(indices)
        return books[bank_ids, indices]

    def target_codes(self, observed_words):
        scores, observed_bits, books = self._scores(observed_words)
        indices = scores.detach().argmax(dim=-1)
        selected = self._select(books, indices)
        codebook_loss = F.mse_loss(selected.float(), observed_bits.detach().float())
        commitment_loss = F.mse_loss(
            observed_bits.float(), selected.detach().float()
        )
        vq_loss = codebook_loss + self.commitment_weight * commitment_loss

        probabilities = torch.softmax(scores.float(), dim=-1)
        usage = probabilities.mean(
            dim=tuple(range(probabilities.ndim - 2))
        )
        usage = usage.clamp_min(1e-8)
        balance_loss = (
            usage * (usage.log() + math.log(float(self.codes)))
        ).sum(dim=-1).mean()
        return indices, vq_loss, balance_loss

    def predict(self, query_words):
        scores, _, books = self._scores(query_words)
        hard_indices = scores.argmax(dim=-1)
        if self.training and torch.is_grad_enabled():
            probabilities = torch.softmax(scores.float(), dim=-1)
            hard_weights = F.one_hot(
                hard_indices, num_classes=self.codes
            ).to(probabilities.dtype)
            weights = hard_weights.detach() - probabilities.detach() + probabilities
            selected = torch.einsum(
                "...bc,bcd->...bd", weights.to(books.dtype), books
            )
            selected = hard_sign(selected)
        else:
            selected = self._select(books, hard_indices)
        return selected.flatten(start_dim=-2), scores, hard_indices


class BinaryNextConcept601(nn.Module):
    """GLIM3_101 plus a causal, hard-binary next-concept route."""

    def __init__(
        self,
        core,
        chunk_size=CHUNK_SIZE_601,
        concept_dim=CONCEPT_DIM_601,
        banks=CONCEPT_BANKS_601,
        codes=CONCEPT_CODES_601,
    ):
        super().__init__()
        if core.dim % concept_dim != 0:
            raise ValueError("core width must divide into the concept width")
        if len(core.context_layers) < 2:
            raise ValueError("binary concept insertion needs at least two core layers")
        self.core = core
        self.chunk_size = int(chunk_size)
        self.concept_dim = int(concept_dim)
        self.fold_width = core.dim // concept_dim
        self.feedback_scale = 0.0
        self.history = GLIMBitMeasureLayer(concept_dim)
        self.query = BitSliceLinear(concept_dim, concept_dim)
        self.codebook = BinaryProductCodebook601(
            concept_dim, banks, codes, COMMITMENT_WEIGHT_601
        )
        self.feedback = BitSliceLinear(concept_dim, core.dim)

    @property
    def dim(self):
        return self.core.dim

    def set_feedback_scale(self, value):
        value = float(value)
        if not 0.0 <= value <= FEEDBACK_SCALE_601 + 1e-12:
            raise ValueError("feedback scale is outside the registered range")
        self.feedback_scale = value

    def prototypes(self):
        return self.core.prototypes()

    def _apply_layer(self, layer, states, context_mode):
        if self.training and USE_LAYER_CHECKPOINT and states.requires_grad:
            return checkpoint(
                lambda active, active_layer=layer: active_layer(
                    active, context_mode=context_mode
                ),
                states,
                use_reentrant=False,
            )
        return layer(states, context_mode=context_mode)

    def _prefix_states(self, token_ids, context_mode="full"):
        states = self.core.encode_ids(token_ids)
        for layer in self.core.context_layers[:-1]:
            states = self._apply_layer(layer, states, context_mode)
        return states

    def _fold_chunk_words(self, prefix_states):
        batch, length, hidden = prefix_states.shape
        chunks = length // self.chunk_size
        if chunks == 0:
            return prefix_states.new_empty(batch, 0, self.concept_dim)
        usable = chunks * self.chunk_size
        chunk_words = fixed_word(
            prefix_states[:, :usable]
            .reshape(batch, chunks, self.chunk_size, hidden)
            .mean(dim=2)
        )
        return fixed_word(
            chunk_words
            .reshape(batch, chunks, self.concept_dim, self.fold_width)
            .mean(dim=-1)
        )

    def _fold_one_chunk(self, chunk_word):
        return fixed_word(
            chunk_word
            .reshape(chunk_word.size(0), self.concept_dim, self.fold_width)
            .mean(dim=-1)
        )

    def _broadcast_feedback(self, feedback_words, length):
        chunks = feedback_words.size(1)
        if chunks == 0:
            return feedback_words.new_zeros(
                feedback_words.size(0), length, self.core.dim
            )
        positions = torch.arange(length, device=feedback_words.device)
        source = torch.div(
            positions - (self.chunk_size - 1),
            self.chunk_size,
            rounding_mode="floor",
        ).clamp(min=0, max=chunks - 1)
        active = (positions >= self.chunk_size - 1).to(
            feedback_words.dtype
        ).view(1, length, 1)
        return feedback_words.index_select(1, source) * active

    def forward(self, token_ids, return_aux=False, context_mode="full"):
        prefix_states = self._prefix_states(token_ids, context_mode=context_mode)
        observed = self._fold_chunk_words(prefix_states)

        if observed.size(1) == 0:
            guided = prefix_states
            zero = prefix_states.sum() * 0.0
            target_codes = torch.empty(
                prefix_states.size(0),
                0,
                self.codebook.banks,
                device=prefix_states.device,
                dtype=torch.long,
            )
            predicted_scores = torch.empty(
                prefix_states.size(0),
                0,
                self.codebook.banks,
                self.codebook.codes,
                device=prefix_states.device,
                dtype=prefix_states.dtype,
            )
            ncp_loss = zero
            vq_loss = zero
            balance_loss = zero
            ncp_correct = torch.zeros((), device=prefix_states.device)
            ncp_total = 0
        else:
            target_codes, vq_loss, balance_loss = self.codebook.target_codes(
                observed
            )
            concept_states = self.history(observed, context_mode="full")
            query_words = self.query(concept_states)
            predicted_words, predicted_scores, _ = self.codebook.predict(query_words)
            feedback_words = self.feedback(predicted_words)
            feedback_sequence = self._broadcast_feedback(
                feedback_words, prefix_states.size(1)
            )
            if self.feedback_scale == 0.0:
                guided = prefix_states
            else:
                guided = fixed_word(
                    prefix_states + self.feedback_scale * feedback_sequence
                )

            if observed.size(1) > 1:
                next_scores = predicted_scores[:, :-1]
                next_targets = target_codes[:, 1:].detach()
                ncp_loss = F.cross_entropy(
                    next_scores.float().reshape(-1, self.codebook.codes),
                    next_targets.reshape(-1),
                )
                predicted_codes = next_scores.detach().argmax(dim=-1)
                ncp_correct = (predicted_codes == next_targets).sum()
                ncp_total = int(next_targets.numel())
            else:
                ncp_loss = predicted_scores.sum() * 0.0
                ncp_correct = torch.zeros((), device=prefix_states.device)
                ncp_total = 0

        final_states = self._apply_layer(
            self.core.context_layers[-1], guided, context_mode
        )
        logits = self.core.score_states(final_states)
        if not return_aux:
            return logits
        return {
            "logits": logits,
            "states": final_states,
            "ncp_loss": ncp_loss,
            "vq_loss": vq_loss,
            "balance_loss": balance_loss,
            "ncp_correct": ncp_correct,
            "ncp_total": ncp_total,
            "target_codes": target_codes,
            "predicted_scores": predicted_scores,
        }

    def step_token(self, token_ids, recurrent_state=None):
        state = self.core.encode_ids(token_ids)
        if state.ndim == 3:
            if state.size(1) != 1:
                raise ValueError("step_token accepts one token per batch")
            state = state[:, 0]

        if recurrent_state is None:
            core_caches = [None] * len(self.core.context_layers)
            concept_cache = None
            chunk_sum = torch.zeros_like(state)
            chunk_count = 0
            active_feedback = None
        else:
            (
                core_caches,
                concept_cache,
                chunk_sum,
                chunk_count,
                active_feedback,
            ) = recurrent_state

        next_core_caches = []
        for index, layer in enumerate(self.core.context_layers[:-1]):
            state, next_cache, _ = layer.step(
                state, cache=core_caches[index]
            )
            next_core_caches.append(next_cache)

        chunk_sum = chunk_sum + state
        chunk_count = int(chunk_count) + 1
        if chunk_count == self.chunk_size:
            chunk_word = fixed_word(chunk_sum / float(self.chunk_size))
            observed = self._fold_one_chunk(chunk_word)
            concept_state, concept_cache, _ = self.history.step(
                observed, cache=concept_cache
            )
            query_word = self.query(concept_state)
            predicted_word, _, _ = self.codebook.predict(query_word)
            active_feedback = self.feedback(predicted_word)
            chunk_sum = torch.zeros_like(chunk_sum)
            chunk_count = 0

        guided = state
        if active_feedback is not None and self.feedback_scale != 0.0:
            guided = fixed_word(
                state + self.feedback_scale * active_feedback
            )
        final_state, final_cache, _ = self.core.context_layers[-1].step(
            guided, cache=core_caches[-1]
        )
        next_core_caches.append(final_cache)
        logits = self.core.score_states(final_state)
        next_recurrent = (
            next_core_caches,
            concept_cache,
            chunk_sum,
            chunk_count,
            active_feedback,
        )
        return logits, next_recurrent, final_state


def _set_feedback_scale_601(model, step):
    fraction = min(1.0, max(0.0, step / max(1, FEEDBACK_WARMUP_601)))
    scale = FEEDBACK_SCALE_601 * fraction
    model.set_feedback_scale(scale)
    return scale


def _seed_601(seed):
    seed = int(seed)
    numpy_seed = seed % (2**32)
    torch_seed = seed % (2**63 - 1)
    random.seed(seed)
    np.random.seed(numpy_seed)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)


def _load_source_pair_601(checkpoint_path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != SOURCE_VERSION_601:
        raise AssertionError("source is not GLIM3_101")
    if payload.get("complete") is not True or int(payload.get("data_m", -1)) != 100:
        raise AssertionError("source is not the completed GLIM3_101 100M track")
    char2idx = payload.get("char2idx")
    state = payload.get("model_state")
    if not isinstance(char2idx, dict) or char2idx.get("<UNK>") != 0:
        raise AssertionError("source vocabulary is invalid")
    if not isinstance(state, dict) or "frame_table" not in state:
        raise AssertionError("source model state is invalid")
    frame_table = state["frame_table"].detach().float()
    if tuple(frame_table.shape) != (len(char2idx), TOTAL_BITS):
        raise AssertionError("source frame table and vocabulary disagree")

    model_data = SimpleNamespace(frame_table=frame_table, char2idx=char2idx)
    model_a, probe_a = _build_model_101(model_data)
    model_a.load_state_dict(state, strict=True)
    _set_assembly_scale_101(model_a, ASSEMBLY_WARMUP_STEPS_101)
    del probe_a

    core_b, probe_b = _build_model_101(model_data)
    core_b.load_state_dict(state, strict=True)
    _set_assembly_scale_101(core_b, ASSEMBLY_WARMUP_STEPS_101)
    del probe_b

    _seed_601(SCOUT_SEED_601 + 17)
    model_b = BinaryNextConcept601(core_b).to(DEVICE)
    model_a = model_a.to(DEVICE)
    model_a.eval()
    model_b.eval()
    model_b.set_feedback_scale(0.0)

    probe_ids = torch.arange(1, 34, device=DEVICE).remainder(
        len(char2idx) - 1
    ).add(1).view(1, 33)
    with torch.inference_mode(), autocast_ctx():
        logits_a = model_a(probe_ids)
        logits_b = model_b(probe_ids)
    max_abs = float((logits_a.float() - logits_b.float()).abs().max().cpu())
    mismatch = float(
        (logits_a.argmax(dim=-1) != logits_b.argmax(dim=-1))
        .float().mean().cpu()
    )
    if max_abs != 0.0 or mismatch != 0.0:
        raise AssertionError(
            f"step-0 identity failed: max={max_abs:.3e} mismatch={mismatch:.3e}"
        )

    id2char = {
        token_id: character
        for character, token_id in char2idx.items()
        if character != "<UNK>"
    }
    source_meta = {
        "code_version": payload["code_version"],
        "data_m": int(payload["data_m"]),
        "completed_steps": int(payload["track_result"]["steps"]),
        "validation_bpc": float(
            payload["track_result"]["final"]["validation"]["glim_bpc"]
        ),
    }
    del state, frame_table, payload
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model_a, model_b, char2idx, id2char, source_meta, {
        "max_abs": max_abs,
        "argmax_mismatch": mismatch,
    }


def _read_scout_data_601(corpus_path, char2idx):
    required = VAL_END_601 + SEQ_LEN + 1
    print(f"[601-DATA] reading {required:,} chars from {corpus_path}")
    with open(corpus_path, "r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(
            f"corpus too short: need={required:,} got={len(text):,}"
        )
    prefix_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    ids = np.fromiter(
        (char2idx.get(character, 0) for character in text),
        dtype=np.int32,
        count=len(text),
    )
    del text
    unknown = int((ids == 0).sum())
    if unknown:
        raise RuntimeError(
            f"GLIM3_101 fixed vocabulary produced {unknown:,} unknown chars"
        )
    return ids, prefix_sha


def _schedule_601(steps, batch_size):
    rng = np.random.default_rng(SCOUT_SEED_601 + 101)
    high = TRAIN_END_601 - SEQ_LEN - 1
    return rng.integers(
        0, high, size=(steps, batch_size), dtype=np.int64
    )


def _validation_starts_601(windows):
    high = VAL_END_601 - SEQ_LEN - 1
    return np.linspace(
        VAL_START_601, high, num=windows, dtype=np.int64
    )


def _parameter_count_601(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _new_parameter_count_601(model):
    return int(
        sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if not name.startswith("core.")
        )
    )


def _lr_lambda_601(total_steps):
    def schedule(step):
        if step < SCOUT_WARMUP_601:
            return max((step + 1) / SCOUT_WARMUP_601, 1e-3)
        progress = (step - SCOUT_WARMUP_601) / max(
            1, total_steps - SCOUT_WARMUP_601
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return SCOUT_MIN_LR_RATIO_601 + (
            1.0 - SCOUT_MIN_LR_RATIO_601
        ) * cosine

    return schedule


def _make_scaler_601():
    return torch.amp.GradScaler("cuda", enabled=bool(USE_SCALER))


def _train_a_601(model, optimizer, scaler, x, y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with autocast_ctx():
        logits = model(x)
        loss = training_cross_entropy(logits, y)
    metric_ce = raw_cross_entropy(logits.detach(), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), SCOUT_MAX_GRAD_NORM_601
    )
    scaler.step(optimizer)
    scaler.update()
    clamp_binary_latents(model)
    return {
        "loss": float(loss.detach()),
        "bpc": float(metric_ce) / math.log(2.0),
        "grad": float(grad),
    }


def _train_b_601(model, optimizer, scaler, x, y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with autocast_ctx():
        output = model(x, return_aux=True)
        primary = training_cross_entropy(output["logits"], y)
        loss = (
            primary
            + NCP_WEIGHT_601 * output["ncp_loss"]
            + VQ_WEIGHT_601 * output["vq_loss"]
            + BALANCE_WEIGHT_601 * output["balance_loss"]
        )
    metric_ce = raw_cross_entropy(output["logits"].detach(), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), SCOUT_MAX_GRAD_NORM_601
    )
    scaler.step(optimizer)
    scaler.update()
    clamp_binary_latents(model)
    correct = float(output["ncp_correct"].detach())
    total = max(int(output["ncp_total"]), 1)
    return {
        "loss": float(loss.detach()),
        "primary": float(primary.detach()),
        "bpc": float(metric_ce) / math.log(2.0),
        "ncp_loss": float(output["ncp_loss"].detach()),
        "vq_loss": float(output["vq_loss"].detach()),
        "balance_loss": float(output["balance_loss"].detach()),
        "ncp_accuracy": correct / total,
        "grad": float(grad),
    }


@torch.inference_mode()
def _evaluate_601(model, ids, starts, batch_size=8):
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    correct = 0
    tokens = 0
    is_concept = isinstance(model, BinaryNextConcept601)
    ncp_correct = 0
    ncp_total = 0
    code_counts = None
    ncp_weighted_sum = 0.0

    for left in range(0, len(starts), batch_size):
        active_starts = starts[left : left + batch_size]
        x, y = pack_batch(active_starts, ids)
        with autocast_ctx():
            output = model(x, return_aux=True) if is_concept else model(x)
        logits = output["logits"] if is_concept else output
        loss_sum += float(raw_cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(dim=-1) == y).sum())
        tokens += int(y.numel())

        if is_concept:
            batch_ncp_total = int(output["ncp_total"])
            ncp_total += batch_ncp_total
            ncp_correct += int(output["ncp_correct"])
            ncp_weighted_sum += float(output["ncp_loss"]) * batch_ncp_total
            target = output["target_codes"][:, 1:].detach().cpu()
            if code_counts is None:
                code_counts = torch.zeros(
                    model.codebook.banks,
                    model.codebook.codes,
                    dtype=torch.long,
                )
            for bank in range(model.codebook.banks):
                code_counts[bank] += torch.bincount(
                    target[..., bank].reshape(-1),
                    minlength=model.codebook.codes,
                )

    if was_training:
        model.train()
    ce = loss_sum / max(tokens, 1)
    result = {
        "windows": int(len(starts)),
        "tokens": tokens,
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "accuracy": correct / max(tokens, 1),
    }
    if is_concept:
        active_ratios = []
        perplexities = []
        for bank in range(model.codebook.banks):
            counts = code_counts[bank].float()
            active_ratios.append(float((counts > 0).float().mean()))
            probability = counts / counts.sum().clamp_min(1.0)
            probability = probability[probability > 0]
            entropy = -(probability * probability.log()).sum()
            perplexities.append(float(entropy.exp()))
        result["concept"] = {
            "ncp_loss": ncp_weighted_sum / max(ncp_total, 1),
            "ncp_accuracy": ncp_correct / max(ncp_total, 1),
            "chance_accuracy": 1.0 / model.codebook.codes,
            "active_code_ratio": float(np.mean(active_ratios)),
            "code_perplexity": float(np.mean(perplexities)),
            "ncp_targets": ncp_total,
            "feedback_scale": float(model.feedback_scale),
        }
    return result


def _repeat4_601(text):
    if len(text) < 4:
        return 0.0
    grams = [text[index : index + 4] for index in range(len(text) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


@torch.inference_mode()
def _generate_601(
    model,
    prompt,
    char2idx,
    id2char,
    seed,
    max_new=GEN_NEW_601,
    temperature=0.85,
    top_k=40,
):
    was_training = model.training
    model.eval()
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)
    recurrent = None
    logits = None
    token_history = []
    for character in prompt:
        token_id = char2idx.get(character, 0)
        token_history.append(token_id)
        token = torch.tensor([token_id], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            logits, recurrent, _ = model.step_token(token, recurrent)

    continuation = []
    for _ in range(max_new):
        scores = logits[0].float().clone()
        scores[0] = -torch.inf
        values, indices = torch.topk(
            scores / temperature, min(top_k, scores.numel() - 1)
        )
        probabilities = torch.softmax(values, dim=-1)
        choice = torch.multinomial(
            probabilities, 1, generator=generator
        )
        token_id = int(indices[choice].item())
        token_history.append(token_id)
        continuation.append(id2char.get(token_id, ""))
        token = torch.tensor([token_id], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            logits, recurrent, _ = model.step_token(token, recurrent)
    if was_training:
        model.train()
    text = "".join(continuation)
    return {
        "prompt": prompt,
        "continuation": text,
        "full_text": prompt + text,
        "repeat4": _repeat4_601(text),
        "seed": seed,
    }


def _generation_suite_601(model_a, model_b, char2idx, id2char, step):
    records = []
    for prompt_index, prompt in enumerate(PROMPTS_601):
        seed = SCOUT_SEED_601 + step * 17 + prompt_index
        a = _generate_601(model_a, prompt, char2idx, id2char, seed)
        b = _generate_601(model_b, prompt, char2idx, id2char, seed)
        records.append({"prompt": prompt, "A": a, "B": b})
        print(f"[GEN/{step}/A] {a['full_text']}")
        print(f"[GEN/{step}/B] {b['full_text']}")
        print(
            f"[REPEAT4/{step}] A={a['repeat4']:.4f} "
            f"B={b['repeat4']:.4f}"
        )
    return records


def _save_partial_601(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _atomic_json_dump_101(payload, path)


def _self_test_601():
    global USE_LAYER_CHECKPOINT
    prior_checkpoint_flag = USE_LAYER_CHECKPOINT
    USE_LAYER_CHECKPOINT = False
    try:
        _seed_601(601)
        vocab_size = 17
        frame_table = torch.randint(
            0, 2, (vocab_size, TOTAL_BITS), dtype=torch.float32, device=DEVICE
        )
        frame_table[0].zero_()
        core_a = GLIMBitWordLM(frame_table, dim=128, n_layers=2).to(DEVICE)
        core_b = copy.deepcopy(core_a)
        model_b = BinaryNextConcept601(
            core_b, chunk_size=4, concept_dim=32, banks=4, codes=8
        ).to(DEVICE)
        core_a.eval()
        model_b.eval()
        model_b.set_feedback_scale(0.0)
        x = torch.randint(1, vocab_size, (2, 13), device=DEVICE)
        with torch.inference_mode():
            a_logits = core_a(x)
            b_logits = model_b(x)
        if not torch.equal(a_logits, b_logits):
            raise AssertionError("scale-zero A/B identity failed")

        model_b.set_feedback_scale(FEEDBACK_SCALE_601)
        with torch.inference_mode():
            full = model_b(x)
            recurrent = None
            stepped = []
            for position in range(x.size(1)):
                logits, recurrent, _ = model_b.step_token(
                    x[:, position], recurrent
                )
                stepped.append(logits)
            stepped = torch.stack(stepped, dim=1)
        max_error = float((full.float() - stepped.float()).abs().max())
        relative = max_error / max(float(full.float().abs().max()), 1e-12)
        mismatch = float(
            (full.argmax(dim=-1) != stepped.argmax(dim=-1)).float().mean()
        )
        if relative > 1e-5 or mismatch != 0.0:
            raise AssertionError(
                f"full/step mismatch rel={relative:.3e} argmax={mismatch:.3e}"
            )

        changed = x.clone()
        changed[:, 10:] = torch.randint(
            1, vocab_size, changed[:, 10:].shape, device=DEVICE
        )
        with torch.inference_mode():
            before = model_b(x)
            after = model_b(changed)
        causal_error = float(
            (before[:, :10].float() - after[:, :10].float()).abs().max()
        )
        if causal_error != 0.0:
            raise AssertionError(f"future leakage detected: {causal_error}")

        model_b.train()
        y = torch.randint(1, vocab_size, x.shape, device=DEVICE)
        output = model_b(x, return_aux=True)
        loss = (
            training_cross_entropy(output["logits"], y)
            + NCP_WEIGHT_601 * output["ncp_loss"]
            + VQ_WEIGHT_601 * output["vq_loss"]
            + BALANCE_WEIGHT_601 * output["balance_loss"]
        )
        loss.backward()
        query_grad = model_b.query.weight.grad
        core_grad = model_b.core.context_layers[0].write_projection.weight.grad
        if query_grad is None or not torch.isfinite(query_grad).all():
            raise AssertionError("concept predictor gradient failed")
        if core_grad is None or not torch.isfinite(core_grad).all():
            raise AssertionError("end-to-end core gradient failed")
        if float(query_grad.abs().sum()) == 0.0:
            raise AssertionError("concept predictor gradient is zero")
        if float(core_grad.abs().sum()) == 0.0:
            raise AssertionError("core gradient is zero")
        print(
            "[601-SELF-TEST] PASS "
            f"loss={float(loss):.4f} full-step-rel={relative:.3e} "
            f"causal={causal_error:.1e} ncp-targets={output['ncp_total']}"
        )
    finally:
        USE_LAYER_CHECKPOINT = prior_checkpoint_flag


def run_601(args):
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "GLIM3_601 training needs CUDA; use --allow-cpu only for debugging"
        )
    if args.steps <= 0 or args.batch_size <= 0:
        raise ValueError("steps and batch size must be positive")
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    print(
        f"[601-DEVICE] {DEVICE} AMP={USE_AMP} dtype={AMP_DTYPE} "
        "core=GLIM3_101 binary"
    )
    model_a, model_b, char2idx, id2char, source_meta, identity = (
        _load_source_pair_601(args.checkpoint)
    )
    ids, corpus_sha = _read_scout_data_601(args.corpus, char2idx)
    schedule = _schedule_601(args.steps, args.batch_size)
    probe_starts = _validation_starts_601(args.probe_windows)
    milestone_starts = _validation_starts_601(args.milestone_windows)

    optimizer_a = torch.optim.AdamW(
        model_a.parameters(),
        lr=SCOUT_LR_601,
        weight_decay=SCOUT_WEIGHT_DECAY_601,
    )
    core_parameters_b = list(model_b.core.parameters())
    new_parameters_b = [
        parameter
        for name, parameter in model_b.named_parameters()
        if not name.startswith("core.")
    ]
    optimizer_b = torch.optim.AdamW(
        [
            {
                "params": core_parameters_b,
                "lr": SCOUT_LR_601,
            },
            {
                "params": new_parameters_b,
                "lr": SCOUT_LR_601 * SCOUT_NEW_LR_MULT_601,
            },
        ],
        weight_decay=SCOUT_WEIGHT_DECAY_601,
    )
    scheduler_a = torch.optim.lr_scheduler.LambdaLR(
        optimizer_a, _lr_lambda_601(args.steps)
    )
    scheduler_b = torch.optim.lr_scheduler.LambdaLR(
        optimizer_b, _lr_lambda_601(args.steps)
    )
    scaler_a = _make_scaler_601()
    scaler_b = _make_scaler_601()

    parameters_a = _parameter_count_601(model_a)
    parameters_b = _parameter_count_601(model_b)
    new_parameters = _new_parameter_count_601(model_b)
    config = {
        "experiment": CODE_VERSION_601,
        "source": source_meta,
        "source_checkpoint": os.path.abspath(args.checkpoint),
        "corpus": os.path.abspath(args.corpus),
        "corpus_prefix_sha256": corpus_sha,
        "train_region": [0, TRAIN_END_601],
        "heldout_region": [VAL_START_601, VAL_END_601],
        "seq_len": SEQ_LEN,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "core_lr": SCOUT_LR_601,
        "new_lr": SCOUT_LR_601 * SCOUT_NEW_LR_MULT_601,
        "chunk_size": CHUNK_SIZE_601,
        "concept_dim": CONCEPT_DIM_601,
        "concept_banks": CONCEPT_BANKS_601,
        "codes_per_bank": CONCEPT_CODES_601,
        "concept_address_bits": (
            CONCEPT_BANKS_601 * CONCEPT_ADDRESS_BITS_601
        ),
        "ncp_weight": NCP_WEIGHT_601,
        "vq_weight": VQ_WEIGHT_601,
        "balance_weight": BALANCE_WEIGHT_601,
        "feedback_scale": FEEDBACK_SCALE_601,
        "parameters": {
            "A_101": parameters_a,
            "B_101_plus_binary_ncp": parameters_b,
            "B_new": new_parameters,
            "B_overhead_ratio": new_parameters / max(parameters_a, 1),
        },
        "step0_identity": identity,
        "binary_contract": {
            "hidden_state": "GLIM3_101 six-bit fixed word",
            "weights": "one-bit BitSliceLinear forward",
            "concept_code": "8 x 64-way hard product code = 48 address bits",
            "concept_codebook": "hard bipolar bits",
            "concept_match": "XNOR-equivalent inner product",
            "output": "original GLIM58 frame associative register",
            "float_scaffold": "STE/backprop/CE/AdamW only",
        },
        "claim_boundary": (
            "2k-step continual-pretraining scout; no 2G, packed-speed, "
            "semantic-understanding, or transformer-beating claim"
        ),
    }
    print("[601-CONFIG] " + json.dumps(config, ensure_ascii=False))

    initial_a = _evaluate_601(model_a, ids, milestone_starts)
    initial_b = dict(initial_a)
    curve = [
        {
            "step": 0,
            "A_bpc": initial_a["bpc"],
            "B_bpc": initial_b["bpc"],
            "gain": 0.0,
        }
    ]
    milestones = [
        {
            "step": 0,
            "A": initial_a,
            "B": initial_b,
            "gain": 0.0,
            "generation": [],
        }
    ]
    print(
        f"[MILESTONE 0] A={initial_a['bpc']:.5f} "
        f"B={initial_b['bpc']:.5f} gain=+0.00000 identity=PASS"
    )

    started = time.perf_counter()
    last_a_train = None
    last_b_train = None
    for zero_step in range(args.steps):
        step = zero_step + 1
        x, y = pack_batch(schedule[zero_step], ids)
        shared_seed = SCOUT_SEED_601 * 1_000_003 + step
        _seed_601(shared_seed)
        last_a_train = _train_a_601(
            model_a, optimizer_a, scaler_a, x, y
        )
        _seed_601(shared_seed)
        feedback_scale = _set_feedback_scale_601(model_b, step)
        last_b_train = _train_b_601(
            model_b, optimizer_b, scaler_b, x, y
        )
        scheduler_a.step()
        scheduler_b.step()
        del x, y

        if step % BPC_EVERY_601 == 0 or step == args.steps:
            eval_a = _evaluate_601(model_a, ids, probe_starts)
            eval_b = _evaluate_601(model_b, ids, probe_starts)
            gain = eval_a["bpc"] - eval_b["bpc"]
            record = {
                "step": step,
                "train_A_bpc": last_a_train["bpc"],
                "train_B_bpc": last_b_train["bpc"],
                "A_bpc": eval_a["bpc"],
                "B_bpc": eval_b["bpc"],
                "gain": gain,
                "ncp_loss": eval_b["concept"]["ncp_loss"],
                "ncp_accuracy": eval_b["concept"]["ncp_accuracy"],
                "active_code_ratio": eval_b["concept"]["active_code_ratio"],
                "code_perplexity": eval_b["concept"]["code_perplexity"],
                "feedback_scale": feedback_scale,
                "lr_A": optimizer_a.param_groups[0]["lr"],
                "lr_B_core": optimizer_b.param_groups[0]["lr"],
                "lr_B_new": optimizer_b.param_groups[1]["lr"],
            }
            curve.append(record)
            print(
                f"[BPC {step:5d}] train A={record['train_A_bpc']:.4f} "
                f"B={record['train_B_bpc']:.4f} | heldout "
                f"A={record['A_bpc']:.4f} B={record['B_bpc']:.4f} "
                f"gain={gain:+.4f}"
            )
            print(
                f"[NCP {step:5d}] loss={record['ncp_loss']:.4f} "
                f"acc={record['ncp_accuracy']:.3%} "
                f"chance={1.0 / CONCEPT_CODES_601:.3%} "
                f"active={record['active_code_ratio']:.3%} "
                f"ppl={record['code_perplexity']:.2f} "
                f"scale={feedback_scale:.5f}"
            )

        if step % GEN_EVERY_601 == 0 or step == args.steps:
            full_a = _evaluate_601(model_a, ids, milestone_starts)
            full_b = _evaluate_601(model_b, ids, milestone_starts)
            full_gain = full_a["bpc"] - full_b["bpc"]
            print(
                f"[MILESTONE {step}] A={full_a['bpc']:.5f} "
                f"B={full_b['bpc']:.5f} gain={full_gain:+.5f}"
            )
            generations = _generation_suite_601(
                model_a, model_b, char2idx, id2char, step
            )
            milestone = {
                "step": step,
                "A": full_a,
                "B": full_b,
                "gain": full_gain,
                "generation": generations,
            }
            milestones.append(milestone)
            partial = {
                "experiment": CODE_VERSION_601,
                "completed": False,
                "step": step,
                "config": config,
                "curve": curve,
                "milestones": milestones,
                "elapsed_seconds": time.perf_counter() - started,
            }
            _save_partial_601(args.results, partial)
            print(f"[SAVE] {args.results} step={step} (JSON only)")

    final = milestones[-1]
    concept = final["B"]["concept"]
    gain = float(final["gain"])
    recent = [item["gain"] for item in milestones[-3:]]
    learned_codes = concept["ncp_accuracy"] >= 2.0 * concept["chance_accuracy"]
    healthy_codes = concept["active_code_ratio"] >= 0.25
    bpc_pass = gain >= 0.010 and all(value > 0 for value in recent)
    if bpc_pass and learned_codes and healthy_codes:
        verdict = "BINARY_NCP_SCOUT_PASS"
    elif learned_codes and healthy_codes and gain > 0:
        verdict = "BINARY_NCP_WEAK_POSITIVE"
    elif not healthy_codes:
        verdict = "BINARY_NCP_CODEBOOK_COLLAPSE"
    else:
        verdict = "BINARY_NCP_NO_GAIN"
    result = {
        "experiment": CODE_VERSION_601,
        "completed": True,
        "config": config,
        "curve": curve,
        "milestones": milestones,
        "final": final,
        "gates": {
            "bpc_gain_ge_001_and_recent_positive": bpc_pass,
            "ncp_accuracy_ge_2x_chance": learned_codes,
            "active_code_ratio_ge_025": healthy_codes,
        },
        "verdict": verdict,
        "elapsed_seconds": time.perf_counter() - started,
        "artifacts": {
            "results": args.results,
            "checkpoints_saved": 0,
        },
    }
    _save_partial_601(args.results, result)
    print(
        f"\n[FINAL] {verdict} | A={final['A']['bpc']:.5f} "
        f"B={final['B']['bpc']:.5f} gain={gain:+.5f} "
        f"ncp={concept['ncp_accuracy']:.3%} "
        f"active={concept['active_code_ratio']:.3%}"
    )
    print(f"[SAVE] {args.results}")


def main_601():
    parser = argparse.ArgumentParser(
        description="GLIM3 601 binary next-concept Colab scout"
    )
    parser.add_argument("--self-test-601", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_SOURCE_601)
    parser.add_argument("--corpus", default=CORPUS_PATH)
    parser.add_argument("--results", default=DEFAULT_RESULTS_601)
    parser.add_argument("--steps", type=int, default=SCOUT_STEPS_601)
    parser.add_argument("--batch-size", type=int, default=SCOUT_BATCH_601)
    parser.add_argument("--probe-windows", type=int, default=PROBE_WINDOWS_601)
    parser.add_argument(
        "--milestone-windows", type=int, default=MILESTONE_WINDOWS_601
    )
    parser.add_argument("--allow-cpu", action="store_true")
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[601-ARGS] ignoring notebook arguments: {unknown}")
    if args.self_test_601:
        _self_test_601()
    else:
        run_601(args)


# ============================================================
# GLIM3 606 dynamic GLIM-address patch experiment
# ============================================================
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 606: dynamic GLIM-address patch memory scout."""

import argparse
import copy
import gc
import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

import sys
glim = sys.modules[__name__]


CODE_VERSION_606 = "GLIM3_606_DYNAMIC_GLIM_ADDRESS_PATCH_V1"
SCOUT_SEED_606 = 606_101
SCOUT_STEPS_606 = 6_000
SCOUT_BATCH_606 = 32
CORE_LR_606 = 1.0e-4
NEW_LR_MULT_606 = 4.0
WEIGHT_DECAY_606 = 0.01
MAX_GRAD_NORM_606 = 1.0
WARMUP_STEPS_606 = 100
MIN_LR_RATIO_606 = 0.10

PATCH_DIM_606 = 128
TARGET_PATCH_LEN_606 = 4.0
MAX_PATCH_LEN_606 = 8
PATCH_ROTATION_606 = 13
PATCH_SCALE_606 = 1.0 / 8.0
PATCH_WARMUP_606 = 250
CALIBRATION_WINDOWS_606 = 32

PROBE_WINDOWS_606 = 64
MILESTONE_WINDOWS_606 = 256
BPC_EVERY_606 = 100
GEN_EVERY_606 = 1_000
GEN_NEW_606 = 160

PROMPTS_606 = (
    "오늘 연구실에서 우리는",
    "인공지능이 긴 문맥을 기억하려면",
    "사랑이란",
)

if os.path.isdir("/content/drive/MyDrive"):
    OUTPUT_ROOT_606 = "/content/drive/MyDrive/GLIM3_606"
    DEFAULT_SOURCE_606 = "/content/drive/MyDrive/glim3_101_100m_ep1_final.pt"
    DEFAULT_CORPUS_606 = "/content/drive/MyDrive/korean_corpus.txt"
else:
    OUTPUT_ROOT_606 = os.path.join(glim.LOCAL_ROOT, "GLIM3_606")
    DEFAULT_SOURCE_606 = os.path.join(
        glim.LOCAL_ROOT, "glim3_101_100m_ep1_final.pt"
    )
    DEFAULT_CORPUS_606 = glim.CORPUS_PATH

DEFAULT_RESULTS_606 = os.path.join(OUTPUT_ROOT_606, "glim3_606_results.json")
DEFAULT_LATEST_606 = os.path.join(OUTPUT_ROOT_606, "glim3_606_latest.pt")
DEFAULT_FINAL_606 = os.path.join(OUTPUT_ROOT_606, "glim3_606_final.pt")


def _seed_606(seed):
    glim._seed_601(int(seed))


def _hard_boundary_table_606(char2idx):
    table = torch.zeros(len(char2idx), dtype=torch.bool)
    for character in "\n\r.!?。！？":
        token_id = char2idx.get(character)
        if token_id is not None:
            table[token_id] = True
    return table


class GLIMLatentPatch606(nn.Module):
    """A causal slow memory over dynamic addresses compiled from raw GLIM58."""

    def __init__(
        self,
        core,
        hard_boundary_table,
        patch_dim=PATCH_DIM_606,
        max_patch_len=MAX_PATCH_LEN_606,
        patch_rotation=PATCH_ROTATION_606,
    ):
        super().__init__()
        if patch_dim % len(glim.TIME_HORIZONS) != 0:
            raise ValueError("patch_dim must divide across time horizons")
        if patch_dim < glim.TOTAL_BITS:
            raise ValueError("patch_dim must preserve the complete GLIM frame")
        self.core = core
        self.patch_dim = int(patch_dim)
        self.max_patch_len = int(max_patch_len)
        self.patch_rotation = int(patch_rotation)
        self.patch_body = glim.GLIMBitMeasureLayer(self.patch_dim)
        self.patch_to_local = glim.BitSliceLinear(
            self.patch_dim, self.core.dim, bias=False
        )
        self.register_buffer(
            "hard_boundary_table", hard_boundary_table.detach().bool().clone()
        )
        seed = torch.where(
            torch.arange(self.patch_dim) % 2 == 0,
            torch.ones(self.patch_dim),
            -torch.ones(self.patch_dim),
        ).float()
        self.register_buffer("tie_seed", seed)
        self.register_buffer("margin_threshold", torch.tensor(0.0))
        self.patch_scale = 0.0

    @property
    def dim(self):
        return self.core.dim

    def set_margin_threshold(self, threshold):
        self.margin_threshold.fill_(float(threshold))

    def set_patch_scale(self, scale):
        self.patch_scale = float(scale)

    @staticmethod
    def _top2_margin(base_logits):
        values = torch.topk(base_logits.detach().float(), k=2, dim=-1).values
        return values[..., 0] - values[..., 1]

    def _layout(self, token_ids, base_logits):
        batch, length = token_ids.shape
        margins = self._top2_margin(base_logits)
        patch_ids = torch.zeros(
            batch, length, dtype=torch.long, device=token_ids.device
        )
        relative = torch.zeros_like(patch_ids)
        patch_index = torch.zeros(batch, dtype=torch.long, device=token_ids.device)
        patch_length = torch.ones(batch, dtype=torch.long, device=token_ids.device)
        dynamic_count = torch.zeros((), dtype=torch.long, device=token_ids.device)
        hard_count = torch.zeros_like(dynamic_count)
        forced_count = torch.zeros_like(dynamic_count)

        for position in range(1, length):
            previous_token = token_ids[:, position - 1]
            hard = self.hard_boundary_table[previous_token]
            dynamic = margins[:, position - 1] <= self.margin_threshold
            forced = patch_length >= self.max_patch_len
            boundary = hard | dynamic | forced

            hard_only = hard
            dynamic_only = dynamic & ~hard
            forced_only = forced & ~hard & ~dynamic
            hard_count = hard_count + hard_only.sum()
            dynamic_count = dynamic_count + dynamic_only.sum()
            forced_count = forced_count + forced_only.sum()

            patch_index = patch_index + boundary.long()
            patch_ids[:, position] = patch_index
            patch_length = torch.where(
                boundary, torch.ones_like(patch_length), patch_length + 1
            )
            relative[:, position] = patch_length - 1

        patch_counts = patch_index + 1
        return {
            "patch_ids": patch_ids,
            "relative": relative,
            "patch_counts": patch_counts,
            "margins": margins,
            "dynamic_boundaries": dynamic_count,
            "hard_boundaries": hard_count,
            "forced_boundaries": forced_count,
        }

    def _raw_glim_addresses(self, token_ids):
        frames = self.core.frame_table[token_ids].mul(2).sub(1)
        repeats = math.ceil(self.patch_dim / glim.TOTAL_BITS)
        return frames.repeat(1, 1, repeats)[..., : self.patch_dim]

    def _patch_addresses(self, token_ids, layout):
        char_addresses = self._raw_glim_addresses(token_ids)
        rotated = torch.zeros_like(char_addresses)
        relative = layout["relative"]
        for position in range(self.max_patch_len):
            active = (relative == position).unsqueeze(-1)
            candidate = torch.roll(
                char_addresses,
                shifts=position * self.patch_rotation,
                dims=-1,
            )
            rotated = torch.where(active, candidate, rotated)

        batch, _, width = rotated.shape
        max_patches = int(layout["patch_counts"].max().item())
        sums = self.tie_seed.to(rotated.dtype).view(1, 1, width).expand(
            batch, max_patches, width
        ).clone()
        scatter_index = layout["patch_ids"].unsqueeze(-1).expand_as(rotated)
        sums.scatter_add_(1, scatter_index, rotated)
        addresses = glim.hard_sign(sums)
        patch_range = torch.arange(max_patches, device=token_ids.device).view(1, -1)
        valid = patch_range < layout["patch_counts"].view(-1, 1)
        return addresses * valid.unsqueeze(-1).to(addresses.dtype), valid

    def _feedback_sequence(self, token_ids, base_logits):
        layout = self._layout(token_ids, base_logits)
        addresses, valid = self._patch_addresses(token_ids, layout)
        patch_context = self.patch_body(addresses, context_mode="full")
        patch_context = patch_context * valid.unsqueeze(-1).to(patch_context.dtype)
        previous_context = torch.zeros_like(patch_context)
        if patch_context.size(1) > 1:
            previous_context[:, 1:] = patch_context[:, :-1]
        patch_feedback = self.patch_to_local(previous_context)
        gather_index = layout["patch_ids"].unsqueeze(-1).expand(
            -1, -1, self.core.dim
        )
        feedback = torch.gather(patch_feedback, 1, gather_index)
        diagnostics = {
            "patches": layout["patch_counts"].sum(),
            "tokens": token_ids.numel(),
            "dynamic_boundaries": layout["dynamic_boundaries"],
            "hard_boundaries": layout["hard_boundaries"],
            "forced_boundaries": layout["forced_boundaries"],
            "margin_sum": layout["margins"].sum(),
            "margin_count": layout["margins"].numel(),
        }
        return feedback, diagnostics

    def forward(self, token_ids, return_aux=False, context_mode="full"):
        base_logits, local_states = self.core(
            token_ids, return_states=True, context_mode=context_mode
        )
        if context_mode != "full":
            raise ValueError("GLIM3 606 full forward requires full context")
        feedback, diagnostics = self._feedback_sequence(token_ids, base_logits)
        if self.patch_scale == 0.0:
            logits = base_logits
        else:
            enhanced = glim.fixed_word(
                local_states + float(self.patch_scale) * feedback
            )
            logits = self.core.score_states(enhanced)
        if not return_aux:
            return logits
        return {
            "logits": logits,
            "base_logits": base_logits,
            "patch_scale": float(self.patch_scale),
            **diagnostics,
        }

    def _single_char_address(self, token_ids, relative_position):
        frames = self.core.frame_table[token_ids].mul(2).sub(1)
        repeats = math.ceil(self.patch_dim / glim.TOTAL_BITS)
        address = frames.repeat(1, repeats)[..., : self.patch_dim]
        return torch.roll(
            address,
            shifts=int(relative_position) * self.patch_rotation,
            dims=-1,
        )

    def step_token(self, token_ids, recurrent_state=None):
        if token_ids.ndim != 1 or token_ids.size(0) != 1:
            raise ValueError("GLIM3 606 step mode currently supports batch=1")
        if recurrent_state is None:
            core_cache = None
            patch_cache = None
            patch_sum = self.tie_seed.to(
                device=token_ids.device, dtype=self.core.frame_table.dtype
            ).view(1, -1).clone()
            patch_length = 0
            previous_margin = None
            previous_token = None
            active_feedback = torch.zeros(
                1,
                self.core.dim,
                device=token_ids.device,
                dtype=self.core.frame_table.dtype,
            )
        else:
            (
                core_cache,
                patch_cache,
                patch_sum,
                patch_length,
                previous_margin,
                previous_token,
                active_feedback,
            ) = recurrent_state

        if previous_margin is not None:
            hard = bool(self.hard_boundary_table[int(previous_token)])
            dynamic = float(previous_margin) <= float(self.margin_threshold)
            forced = int(patch_length) >= self.max_patch_len
            if hard or dynamic or forced:
                patch_address = glim.hard_sign(patch_sum)
                patch_context, patch_cache, _ = self.patch_body.step(
                    patch_address, cache=patch_cache
                )
                active_feedback = self.patch_to_local(patch_context)
                patch_sum = self.tie_seed.to(
                    device=token_ids.device, dtype=patch_sum.dtype
                ).view(1, -1).clone()
                patch_length = 0

        base_logits, core_cache, local_state = self.core.step_token(
            token_ids, core_cache
        )
        char_address = self._single_char_address(token_ids, patch_length)
        patch_sum = patch_sum + char_address.to(patch_sum.dtype)
        patch_length = int(patch_length) + 1

        if self.patch_scale == 0.0:
            logits = base_logits
            enhanced = local_state
        else:
            enhanced = glim.fixed_word(
                local_state + float(self.patch_scale) * active_feedback
            )
            logits = self.core.score_states(enhanced)
        previous_margin = self._top2_margin(base_logits)[0]
        previous_token = int(token_ids[0])
        next_state = (
            core_cache,
            patch_cache,
            patch_sum,
            patch_length,
            previous_margin,
            previous_token,
            active_feedback,
        )
        return logits, next_state, enhanced


def _load_source_pair_606(checkpoint_path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != glim.SOURCE_VERSION_601:
        raise AssertionError("source is not GLIM3 101")
    if payload.get("complete") is not True or int(payload.get("data_m", -1)) != 100:
        raise AssertionError("source is not the completed GLIM3 101 100M track")
    char2idx = payload.get("char2idx")
    state = payload.get("model_state")
    if not isinstance(char2idx, dict) or char2idx.get("<UNK>") != 0:
        raise AssertionError("source vocabulary is invalid")
    if not isinstance(state, dict) or "frame_table" not in state:
        raise AssertionError("source model state is invalid")

    frame_table = state["frame_table"].detach().float()
    data = SimpleNamespace(frame_table=frame_table, char2idx=char2idx)
    model_a, probe_a = glim._build_model_101(data)
    del probe_a
    model_a.load_state_dict(state, strict=True)
    glim._set_assembly_scale_101(model_a, glim.ASSEMBLY_WARMUP_STEPS_101)

    core_b, probe_b = glim._build_model_101(data)
    del probe_b
    core_b.load_state_dict(state, strict=True)
    glim._set_assembly_scale_101(core_b, glim.ASSEMBLY_WARMUP_STEPS_101)
    _seed_606(SCOUT_SEED_606 + 17)
    model_b = GLIMLatentPatch606(
        core_b, _hard_boundary_table_606(char2idx)
    ).to(glim.DEVICE)
    model_a = model_a.to(glim.DEVICE)
    model_a.eval()
    model_b.eval()
    model_b.set_patch_scale(0.0)

    probe_ids = torch.arange(1, 34, device=glim.DEVICE).remainder(
        len(char2idx) - 1
    ).add(1).view(1, 33)
    with torch.inference_mode(), glim.autocast_ctx():
        logits_a = model_a(probe_ids)
        logits_b = model_b(probe_ids)
    max_abs = float((logits_a.float() - logits_b.float()).abs().max().cpu())
    mismatch = float(
        (logits_a.argmax(dim=-1) != logits_b.argmax(dim=-1))
        .float().mean().cpu()
    )
    if max_abs != 0.0 or mismatch != 0.0:
        raise AssertionError(
            f"step-0 identity failed: max={max_abs:.3e} mismatch={mismatch:.3e}"
        )

    id2char = {
        token_id: character
        for character, token_id in char2idx.items()
        if character != "<UNK>"
    }
    track = payload.get("track_result", {})
    source_meta = {
        "code_version": payload["code_version"],
        "data_m": int(payload["data_m"]),
        "completed_steps": int(track.get("steps", -1)),
        "validation_bpc": float(
            track.get("final", {}).get("validation", {}).get("glim_bpc", math.nan)
        ),
    }
    identity = {"max_abs": max_abs, "argmax_mismatch": mismatch}
    del payload, state, frame_table
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model_a, model_b, char2idx, id2char, source_meta, identity


@torch.inference_mode()
def _calibrate_threshold_606(model, ids, starts, target_length):
    was_training = model.training
    model.eval()
    all_margins = []
    all_tokens = []
    for left in range(0, len(starts), 8):
        x, _ = glim.pack_batch(starts[left : left + 8], ids)
        with glim.autocast_ctx():
            logits = model(x)
        all_margins.append(
            GLIMLatentPatch606._top2_margin(logits).detach().cpu().numpy()
        )
        all_tokens.append(x.detach().cpu().numpy())
    margins = np.concatenate(all_margins, axis=0)
    tokens = np.concatenate(all_tokens, axis=0)
    hard_table = model.hard_boundary_table.detach().cpu().numpy()

    def average_length(threshold):
        total_patches = 0
        for row in range(tokens.shape[0]):
            length = 1
            patches = 1
            for position in range(1, tokens.shape[1]):
                hard = bool(hard_table[tokens[row, position - 1]])
                dynamic = margins[row, position - 1] <= threshold
                forced = length >= model.max_patch_len
                if hard or dynamic or forced:
                    patches += 1
                    length = 1
                else:
                    length += 1
            total_patches += patches
        return float(tokens.size / max(total_patches, 1))

    candidates = []
    flat = margins.reshape(-1)
    for quantile in np.linspace(0.0, 0.50, 101):
        raw = float(np.quantile(flat, quantile))
        threshold = round(raw * 128.0) / 128.0
        avg = average_length(threshold)
        candidates.append((abs(avg - target_length), threshold, avg, quantile))
    _, threshold, avg, quantile = min(candidates, key=lambda item: item[0])
    model.set_margin_threshold(threshold)
    if was_training:
        model.train()
    return {
        "threshold": float(threshold),
        "average_patch_length": float(avg),
        "margin_quantile": float(quantile),
        "windows": int(len(starts)),
    }


def _schedule_606(steps, batch_size):
    rng = np.random.default_rng(SCOUT_SEED_606 + 101)
    high = glim.TRAIN_END_601 - glim.SEQ_LEN - 1
    return rng.integers(0, high, size=(steps, batch_size), dtype=np.int64)


def _lr_lambda_606(total_steps):
    def schedule(step):
        if step < WARMUP_STEPS_606:
            return max((step + 1) / WARMUP_STEPS_606, 1e-3)
        progress = (step - WARMUP_STEPS_606) / max(
            1, total_steps - WARMUP_STEPS_606
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return MIN_LR_RATIO_606 + (1.0 - MIN_LR_RATIO_606) * cosine

    return schedule


def _set_patch_scale_606(model, step):
    fraction = min(1.0, max(0.0, step / max(1, PATCH_WARMUP_606)))
    scale = PATCH_SCALE_606 * fraction
    model.set_patch_scale(scale)
    return scale


def _train_b_606(model, optimizer, scaler, x, y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with glim.autocast_ctx():
        output = model(x, return_aux=True)
        loss = glim.training_cross_entropy(output["logits"], y)
    metric_ce = glim.raw_cross_entropy(output["logits"].detach(), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM_606)
    scaler.step(optimizer)
    scaler.update()
    glim.clamp_binary_latents(model)
    return {
        "loss": float(loss.detach()),
        "bpc": float(metric_ce) / math.log(2.0),
        "grad": float(grad),
        "patches": int(output["patches"].detach()),
        "tokens": int(output["tokens"]),
    }


@torch.inference_mode()
def _evaluate_606(model, ids, starts, batch_size=8):
    was_training = model.training
    model.eval()
    is_patch = isinstance(model, GLIMLatentPatch606)
    loss_sum = 0.0
    correct = 0
    tokens = 0
    patch_totals = {
        "patches": 0,
        "dynamic_boundaries": 0,
        "hard_boundaries": 0,
        "forced_boundaries": 0,
        "margin_sum": 0.0,
        "margin_count": 0,
    }
    for left in range(0, len(starts), batch_size):
        x, y = glim.pack_batch(starts[left : left + batch_size], ids)
        with glim.autocast_ctx():
            output = model(x, return_aux=True) if is_patch else model(x)
        logits = output["logits"] if is_patch else output
        loss_sum += float(glim.raw_cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(dim=-1) == y).sum())
        tokens += int(y.numel())
        if is_patch:
            for key in (
                "patches",
                "dynamic_boundaries",
                "hard_boundaries",
                "forced_boundaries",
                "margin_count",
            ):
                value = output[key]
                patch_totals[key] += int(value.detach()) if torch.is_tensor(value) else int(value)
            patch_totals["margin_sum"] += float(output["margin_sum"].detach())
    if was_training:
        model.train()
    ce = loss_sum / max(tokens, 1)
    result = {
        "windows": int(len(starts)),
        "tokens": tokens,
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "accuracy": correct / max(tokens, 1),
    }
    if is_patch:
        result["patch"] = {
            "average_length": tokens / max(patch_totals["patches"], 1),
            "patches": patch_totals["patches"],
            "dynamic_boundary_rate": patch_totals["dynamic_boundaries"] / max(tokens, 1),
            "hard_boundary_rate": patch_totals["hard_boundaries"] / max(tokens, 1),
            "forced_boundary_rate": patch_totals["forced_boundaries"] / max(tokens, 1),
            "mean_top2_margin": patch_totals["margin_sum"] / max(
                patch_totals["margin_count"], 1
            ),
            "margin_threshold": float(model.margin_threshold),
            "scale": float(model.patch_scale),
        }
    return result


def _generation_suite_606(model_a, model_b, char2idx, id2char, step):
    records = []
    for prompt_index, prompt in enumerate(PROMPTS_606):
        seed = SCOUT_SEED_606 + step * 17 + prompt_index
        a = glim._generate_601(
            model_a,
            prompt,
            char2idx,
            id2char,
            seed,
            max_new=GEN_NEW_606,
        )
        b = glim._generate_601(
            model_b,
            prompt,
            char2idx,
            id2char,
            seed,
            max_new=GEN_NEW_606,
        )
        records.append({"prompt": prompt, "A": a, "B": b})
        print(f"[GEN/{step}/A-101] {a['full_text']}")
        print(f"[GEN/{step}/B-606] {b['full_text']}")
        print(
            f"[REPEAT4/{step}] A={a['repeat4']:.4f} B={b['repeat4']:.4f}"
        )
    return records


def _save_json_606(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    glim._atomic_json_dump_101(payload, path)


def _save_checkpoint_606(path, model, char2idx, step, config, complete):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "code_version": CODE_VERSION_606,
        "complete": bool(complete),
        "step": int(step),
        "model_state": model.state_dict(),
        "char2idx": char2idx,
        "config": config,
    }
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _parameter_count_606(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _new_parameter_count_606(model):
    return int(
        sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if not name.startswith("core.")
        )
    )


def _self_test_606():
    prior_checkpoint = glim.USE_LAYER_CHECKPOINT
    glim.USE_LAYER_CHECKPOINT = False
    try:
        _seed_606(606)
        vocab_size = 19
        frame_table = torch.randint(
            0,
            2,
            (vocab_size, glim.TOTAL_BITS),
            dtype=torch.float32,
            device=glim.DEVICE,
        )
        frame_table[0].zero_()
        core_a = glim.GLIMBitWordLM(frame_table, dim=128, n_layers=2).to(glim.DEVICE)
        core_b = copy.deepcopy(core_a)
        boundary_table = torch.zeros(vocab_size, dtype=torch.bool)
        model_b = GLIMLatentPatch606(
            core_b,
            boundary_table,
            patch_dim=64,
            max_patch_len=4,
            patch_rotation=7,
        ).to(glim.DEVICE)
        model_b.set_margin_threshold(1.0e9)
        x = torch.randint(1, vocab_size, (1, 13), device=glim.DEVICE)

        core_a.eval()
        model_b.eval()
        model_b.set_patch_scale(0.0)
        with torch.inference_mode():
            identity_a = core_a(x)
            identity_b = model_b(x)
        if not torch.equal(identity_a, identity_b):
            raise AssertionError("scale-zero A/B identity failed")

        model_b.set_patch_scale(PATCH_SCALE_606)
        with torch.inference_mode():
            full = model_b(x)
            recurrent = None
            stepped = []
            for position in range(x.size(1)):
                logits, recurrent, _ = model_b.step_token(
                    x[:, position], recurrent
                )
                stepped.append(logits)
            stepped = torch.stack(stepped, dim=1)
        max_error = float((full.float() - stepped.float()).abs().max())
        relative = max_error / max(float(full.float().abs().max()), 1e-12)
        mismatch = float(
            (full.argmax(dim=-1) != stepped.argmax(dim=-1)).float().mean()
        )
        if relative > 1e-5 or mismatch != 0.0:
            raise AssertionError(
                f"full/step mismatch rel={relative:.3e} argmax={mismatch:.3e}"
            )

        changed = x.clone()
        changed[:, 9:] = torch.randint(
            1, vocab_size, changed[:, 9:].shape, device=glim.DEVICE
        )
        with torch.inference_mode():
            before = model_b(x)
            after = model_b(changed)
        causal_error = float(
            (before[:, :9].float() - after[:, :9].float()).abs().max()
        )
        if causal_error != 0.0:
            raise AssertionError(f"future leakage detected: {causal_error}")

        model_b.train()
        model_b.zero_grad(set_to_none=True)
        y = torch.randint(1, vocab_size, x.shape, device=glim.DEVICE)
        loss = glim.training_cross_entropy(model_b(x), y)
        loss.backward()
        new_grad = model_b.patch_to_local.weight.grad
        core_grad = model_b.core.context_layers[0].write_projection.weight.grad
        if new_grad is None or float(new_grad.abs().sum()) == 0.0:
            raise AssertionError("patch branch gradient failed")
        if core_grad is None or float(core_grad.abs().sum()) == 0.0:
            raise AssertionError("end-to-end core gradient failed")
        if not torch.isfinite(new_grad).all() or not torch.isfinite(core_grad).all():
            raise AssertionError("non-finite gradient")
        print(
            "[606-SELF-TEST] PASS "
            f"loss={float(loss):.4f} full-step-rel={relative:.3e} "
            f"causal={causal_error:.1e}"
        )
    finally:
        glim.USE_LAYER_CHECKPOINT = prior_checkpoint


def run_606(args):
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "GLIM3 606 training needs CUDA; use --allow-cpu only for debugging"
        )
    if args.steps <= 0 or args.batch_size <= 0:
        raise ValueError("steps and batch size must be positive")
    print(
        f"[606-DEVICE] {glim.DEVICE} AMP={glim.USE_AMP} "
        f"dtype={glim.AMP_DTYPE} core=GLIM3_101 binary"
    )
    model_a, model_b, char2idx, id2char, source_meta, identity = (
        _load_source_pair_606(args.checkpoint)
    )
    ids, corpus_sha = glim._read_scout_data_601(args.corpus, char2idx)
    schedule = _schedule_606(args.steps, args.batch_size)
    probe_starts = glim._validation_starts_601(args.probe_windows)
    milestone_starts = glim._validation_starts_601(args.milestone_windows)
    calibration_starts = glim._validation_starts_601(CALIBRATION_WINDOWS_606)
    calibration = _calibrate_threshold_606(
        model_b, ids, calibration_starts, TARGET_PATCH_LEN_606
    )

    optimizer_a = torch.optim.AdamW(
        model_a.parameters(), lr=CORE_LR_606, weight_decay=WEIGHT_DECAY_606
    )
    core_parameters_b = list(model_b.core.parameters())
    new_parameters_b = [
        parameter
        for name, parameter in model_b.named_parameters()
        if not name.startswith("core.")
    ]
    optimizer_b = torch.optim.AdamW(
        [
            {"params": core_parameters_b, "lr": CORE_LR_606},
            {"params": new_parameters_b, "lr": CORE_LR_606 * NEW_LR_MULT_606},
        ],
        weight_decay=WEIGHT_DECAY_606,
    )
    scheduler_a = torch.optim.lr_scheduler.LambdaLR(
        optimizer_a, _lr_lambda_606(args.steps)
    )
    scheduler_b = torch.optim.lr_scheduler.LambdaLR(
        optimizer_b, _lr_lambda_606(args.steps)
    )
    scaler_a = glim._make_scaler_601()
    scaler_b = glim._make_scaler_601()

    parameters_a = _parameter_count_606(model_a)
    parameters_b = _parameter_count_606(model_b)
    new_parameters = _new_parameter_count_606(model_b)
    config = {
        "experiment": CODE_VERSION_606,
        "source": source_meta,
        "source_checkpoint": os.path.abspath(args.checkpoint),
        "corpus": os.path.abspath(args.corpus),
        "corpus_prefix_sha256": corpus_sha,
        "train_region": [0, glim.TRAIN_END_601],
        "heldout_region": [glim.VAL_START_601, glim.VAL_END_601],
        "seq_len": glim.SEQ_LEN,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "core_lr": CORE_LR_606,
        "new_lr": CORE_LR_606 * NEW_LR_MULT_606,
        "patch_dim": PATCH_DIM_606,
        "target_patch_length": TARGET_PATCH_LEN_606,
        "max_patch_length": MAX_PATCH_LEN_606,
        "patch_rotation": PATCH_ROTATION_606,
        "patch_scale": PATCH_SCALE_606,
        "calibration": calibration,
        "parameters": {
            "A_101": parameters_a,
            "B_101_plus_patch": parameters_b,
            "B_new": new_parameters,
            "B_overhead_ratio": new_parameters / max(parameters_a, 1),
        },
        "step0_identity": identity,
        "binary_contract": {
            "character_address": "raw GLIM58 bipolar bits, deterministically repeated to 128",
            "patch_address": "position-rotated majority bundle with a deterministic tie bit",
            "boundary": "top2 fixed-logit margin comparator, no softmax",
            "slow_body": "GLIM six-bit memory with one-bit BitSliceLinear weights",
            "feedback": "previous completed patch only; causal six-bit word",
            "output": "original GLIM58 frame associative register",
            "float_scaffold": "STE/backprop/CE/AdamW only",
        },
        "claim_boundary": (
            "6k matched continual-pretraining scout. BPC cannot certify meaning; "
            "milestone text needs human review. No packed-speed, 2G, or transformer claim."
        ),
    }
    print("[606-CONFIG] " + json.dumps(config, ensure_ascii=False))

    initial_a = _evaluate_606(model_a, ids, milestone_starts)
    initial_b = _evaluate_606(model_b, ids, milestone_starts)
    initial_gain = initial_a["bpc"] - initial_b["bpc"]
    if initial_gain != 0.0:
        raise AssertionError(f"step-0 heldout identity failed: gain={initial_gain}")
    curve = [
        {
            "step": 0,
            "A_bpc": initial_a["bpc"],
            "B_bpc": initial_b["bpc"],
            "gain": 0.0,
            "patch": initial_b["patch"],
        }
    ]
    milestones = [
        {
            "step": 0,
            "A": initial_a,
            "B": initial_b,
            "gain": 0.0,
            "generation": [],
        }
    ]
    print(
        f"[MILESTONE 0] A={initial_a['bpc']:.5f} B={initial_b['bpc']:.5f} "
        f"gain=+0.00000 patch={initial_b['patch']['average_length']:.2f} "
        "identity=PASS"
    )

    started = time.perf_counter()
    last_a_train = None
    last_b_train = None
    for zero_step in range(args.steps):
        step = zero_step + 1
        x, y = glim.pack_batch(schedule[zero_step], ids)
        shared_seed = SCOUT_SEED_606 * 1_000_003 + step
        _seed_606(shared_seed)
        last_a_train = glim._train_a_601(
            model_a, optimizer_a, scaler_a, x, y
        )
        _seed_606(shared_seed)
        patch_scale = _set_patch_scale_606(model_b, step)
        last_b_train = _train_b_606(model_b, optimizer_b, scaler_b, x, y)
        scheduler_a.step()
        scheduler_b.step()
        del x, y

        if step % BPC_EVERY_606 == 0 or step == args.steps:
            eval_a = _evaluate_606(model_a, ids, probe_starts)
            eval_b = _evaluate_606(model_b, ids, probe_starts)
            gain = eval_a["bpc"] - eval_b["bpc"]
            patch = eval_b["patch"]
            record = {
                "step": step,
                "train_A_bpc": last_a_train["bpc"],
                "train_B_bpc": last_b_train["bpc"],
                "A_bpc": eval_a["bpc"],
                "B_bpc": eval_b["bpc"],
                "gain": gain,
                "patch": patch,
                "patch_scale": patch_scale,
                "lr_A": optimizer_a.param_groups[0]["lr"],
                "lr_B_core": optimizer_b.param_groups[0]["lr"],
                "lr_B_new": optimizer_b.param_groups[1]["lr"],
            }
            curve.append(record)
            print(
                f"[BPC {step:5d}] train A={record['train_A_bpc']:.4f} "
                f"B={record['train_B_bpc']:.4f} | heldout "
                f"A={record['A_bpc']:.4f} B={record['B_bpc']:.4f} "
                f"gain={gain:+.4f} patch={patch['average_length']:.2f} "
                f"scale={patch_scale:.5f}"
            )

        if step % GEN_EVERY_606 == 0 or step == args.steps:
            full_a = _evaluate_606(model_a, ids, milestone_starts)
            full_b = _evaluate_606(model_b, ids, milestone_starts)
            full_gain = full_a["bpc"] - full_b["bpc"]
            print(
                f"[MILESTONE {step}] A={full_a['bpc']:.5f} "
                f"B={full_b['bpc']:.5f} gain={full_gain:+.5f} "
                f"patch={full_b['patch']['average_length']:.2f}"
            )
            generations = _generation_suite_606(
                model_a, model_b, char2idx, id2char, step
            )
            milestone = {
                "step": step,
                "A": full_a,
                "B": full_b,
                "gain": full_gain,
                "generation": generations,
            }
            milestones.append(milestone)
            partial = {
                "experiment": CODE_VERSION_606,
                "completed": False,
                "step": step,
                "config": config,
                "curve": curve,
                "milestones": milestones,
                "elapsed_seconds": time.perf_counter() - started,
            }
            _save_json_606(args.results, partial)
            _save_checkpoint_606(
                args.latest, model_b, char2idx, step, config, complete=False
            )
            print(f"[SAVE] {args.results} step={step}")
            print(f"[SAVE] {args.latest} step={step}")

    final = milestones[-1]
    gain = float(final["gain"])
    recent = [float(item["gain"]) for item in milestones[-3:]]
    repeat_a = float(
        np.mean([item["A"]["repeat4"] for item in final["generation"]])
    )
    repeat_b = float(
        np.mean([item["B"]["repeat4"] for item in final["generation"]])
    )
    stable_positive = gain >= 0.02 and all(value > 0 for value in recent)
    repeat_ok = repeat_b <= repeat_a + 0.03
    if gain >= 0.05 and stable_positive and repeat_ok:
        verdict = "GLIM_PATCH_STRONG_NUMERIC_SIGNAL_TEXT_REVIEW_REQUIRED"
    elif stable_positive and repeat_ok:
        verdict = "GLIM_PATCH_PROMISING_TEXT_REVIEW_REQUIRED"
    elif gain > 0:
        verdict = "GLIM_PATCH_WEAK_OR_UNSTABLE"
    else:
        verdict = "GLIM_PATCH_NO_GAIN"
    result = {
        "experiment": CODE_VERSION_606,
        "completed": True,
        "config": config,
        "curve": curve,
        "milestones": milestones,
        "final": final,
        "gates": {
            "gain_ge_002_and_recent_positive": stable_positive,
            "repeat_not_worse_by_003": repeat_ok,
            "semantic_quality": "HUMAN_REVIEW_REQUIRED",
        },
        "verdict": verdict,
        "elapsed_seconds": time.perf_counter() - started,
        "artifacts": {
            "results": args.results,
            "latest": args.latest,
            "final": args.final,
        },
    }
    _save_json_606(args.results, result)
    _save_checkpoint_606(
        args.final, model_b, char2idx, args.steps, config, complete=True
    )
    print(
        f"\n[FINAL] {verdict} | A={final['A']['bpc']:.5f} "
        f"B={final['B']['bpc']:.5f} gain={gain:+.5f} "
        f"repeat A={repeat_a:.4f} B={repeat_b:.4f}"
    )
    print(f"[SAVE] {args.results}")
    print(f"[SAVE] {args.final}")


def main_606():
    parser = argparse.ArgumentParser(
        description="GLIM3 606 dynamic GLIM-address patch Colab scout"
    )
    parser.add_argument("--self-test-606", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_SOURCE_606)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS_606)
    parser.add_argument("--results", default=DEFAULT_RESULTS_606)
    parser.add_argument("--latest", default=DEFAULT_LATEST_606)
    parser.add_argument("--final", default=DEFAULT_FINAL_606)
    parser.add_argument("--steps", type=int, default=SCOUT_STEPS_606)
    parser.add_argument("--batch-size", type=int, default=SCOUT_BATCH_606)
    parser.add_argument("--probe-windows", type=int, default=PROBE_WINDOWS_606)
    parser.add_argument(
        "--milestone-windows", type=int, default=MILESTONE_WINDOWS_606
    )
    parser.add_argument("--allow-cpu", action="store_true")
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[606-ARGS] ignoring notebook arguments: {unknown}")
    if args.self_test_606:
        _self_test_606()
    else:
        run_606(args)


if __name__ == "__main__":
    main_606()
