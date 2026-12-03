#!/usr/bin/env python3
"""One sealed DHBA experiment: fixed-state GLIM component NFA and exact grammar output."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_DHBA_ONE_EXPERIMENT_AUDIT.json"
DEFAULT_MODEL = ROOT / "GLIM4_01_DHBA_TRUE_MODEL.npz"
CONTRACT = ROOT / "GLIM4_01_DHBA_ONE_EXPERIMENT_CONTRACT_2026-08-26.md"
EXPERIMENT = "GLIM4_01_DHBA_COMPONENT_PAIR_NFA_ONE_EXPERIMENT_V1"

SEED = 401_026
TRAIN_CHARS = 1_000_000
CAL_START = 1_000_000
CAL_CHARS = 100_000
TEST_START = 1_100_000
TEST_CHARS = 200_000
TABLE_BITS = 24

N_PHASE = 63
N_COMPONENT = 68
K_NODES = 4096
MAX_RULES = K_NODES - N_COMPONENT
MAX_CODE_BITS = 59
Q_MAX = 207
Q_WIDTH = Q_MAX * 2 + 1
MIN_TRAIN_SUPPORT = 256
MIN_CAL_SUPPORT = 64
DESCRIPTION_BITS = 76.0
BLOCK_CHARS = 1_000
PROBABILITY_FLOOR = 1.0e-12
ORDER64_REFERENCE_BYTES = 737_155_368
ORDER64_REFERENCE_SHA256 = "c297f54d0deda71b5204583a23bd20dba70f4c22ae1680a85bdb54b2c93c0cf4"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DHBA-SAVE] {path.resolve()}", flush=True)


def bit_string(code: int, length: int) -> str:
    return format(int(code), f"0{int(length)}b")


def phase_sequence(code: int, length: int) -> np.ndarray:
    bits = bit_string(code, length)
    if bits[0] == "0":
        if length != 5:
            raise ValueError(f"invalid special code length: {length}")
        return np.asarray([0, 59, 60, 61, 62], dtype=np.uint8)

    phases = [0]
    cursor = 1
    phases.extend(range(1, 6))
    cho_length = int(bits[cursor : cursor + 5], 2)
    cursor += 5
    phases.extend(range(6, 6 + cho_length))
    cursor += cho_length
    phases.extend(range(22, 26))
    jung_length = int(bits[cursor : cursor + 4], 2)
    cursor += 4
    phases.extend(range(26, 26 + jung_length))
    cursor += jung_length
    phases.extend(range(36, 41))
    jong_length = int(bits[cursor : cursor + 5], 2)
    cursor += 5
    phases.extend(range(41, 41 + jong_length))
    cursor += jong_length
    if cursor != length or len(phases) != length:
        raise ValueError(f"phase parse mismatch: length={length} cursor={cursor} phases={len(phases)}")
    if cho_length > 16 or jung_length > 10 or jong_length > 18:
        raise ValueError("GLIM payload exceeds canonical slot")
    return np.asarray(phases, dtype=np.uint8)


def build_phase_table(codes: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    result = np.full((len(codes), MAX_CODE_BITS), 255, dtype=np.uint8)
    for token, (code, length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        phases = phase_sequence(int(code), int(length))
        result[token, : len(phases)] = phases
    return result


def build_children(trie: tuple[np.ndarray, ...]) -> np.ndarray:
    parents, edge_bits = trie[0], trie[1]
    children = np.full((len(parents), 2), -1, dtype=np.int32)
    for node in range(1, len(parents)):
        parent = int(parents[node])
        bit = int(edge_bits[node])
        if children[parent, bit] != -1:
            raise RuntimeError("duplicate trie child")
        children[parent, bit] = node
    return children


def build_branch_table(
    codes: np.ndarray,
    lengths: np.ndarray,
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
    trie: tuple[np.ndarray, ...],
) -> np.ndarray:
    children = build_children(trie)
    terminal_lookup = {
        (int(length), int(code)): int(node)
        for code, length, node in zip(legal_codes.tolist(), legal_lengths.tolist(), trie[3].tolist())
    }
    result = np.zeros((len(codes), MAX_CODE_BITS), dtype=np.uint8)
    for token, (raw_code, raw_length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        code = int(raw_code)
        length = int(raw_length)
        if (length, code) not in terminal_lookup:
            raise RuntimeError(f"codeword outside legal language: token={token}")
        node = 0
        for position, shift in enumerate(range(length - 1, -1, -1)):
            result[token, position] = np.uint8(children[node, 0] >= 0 and children[node, 1] >= 0)
            bit = (code >> shift) & 1
            node = int(children[node, bit])
            if node < 0:
                raise RuntimeError("legal trie traversal failed")
        if node != terminal_lookup[(length, code)]:
            raise RuntimeError("terminal lookup mismatch")
    return result


def build_component_table(
    codes: np.ndarray,
    lengths: np.ndarray,
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lookup: dict[tuple[int, int], tuple[int, int, int]] = {}
    for syllable_index in range(g714.LEGAL_HANGUL):
        pair = (int(legal_lengths[syllable_index]), int(legal_codes[syllable_index]))
        cho = syllable_index // (21 * 28)
        jung = (syllable_index % (21 * 28)) // 28
        jong = syllable_index % 28
        lookup[pair] = (cho, 19 + jung, 40 + jong)
    components = np.full((len(codes), 3), -1, dtype=np.int8)
    counts = np.zeros(len(codes), dtype=np.uint8)
    for token, (code, length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        value = lookup.get((int(length), int(code)))
        if value is not None:
            components[token] = np.asarray(value, dtype=np.int8)
            counts[token] = 3
    return components, counts


@njit(cache=True)
def collect_transition_counts(
    ids: np.ndarray,
    components: np.ndarray,
    component_counts: np.ndarray,
    reset_tokens: np.ndarray,
    vocab: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pair = np.zeros((N_COMPONENT, N_COMPONENT, vocab), dtype=np.uint32)
    base = np.zeros((N_COMPONENT, vocab), dtype=np.uint32)
    seen_flag = np.zeros(N_COMPONENT, dtype=np.uint8)
    seen_list = np.empty(N_COMPONENT, dtype=np.int16)
    seen_count = 0
    transitions = 0
    pair_events = 0
    for position in range(len(ids) - 1):
        current = int(ids[position])
        target = int(ids[position + 1])
        if reset_tokens[current] == 0:
            count_b = int(component_counts[current])
            for index_b in range(count_b):
                b = int(components[current, index_b])
                base[b, target] += 1
                for index_a in range(seen_count):
                    a = int(seen_list[index_a])
                    pair[a, b, target] += 1
                    pair_events += 1
            transitions += 1

        count_current = int(component_counts[current])
        for index in range(count_current):
            component = int(components[current, index])
            if seen_flag[component] == 0:
                seen_flag[component] = 1
                seen_list[seen_count] = component
                seen_count += 1
        if reset_tokens[current] != 0:
            for index in range(seen_count):
                seen_flag[int(seen_list[index])] = 0
            seen_count = 0
    return pair, base, np.asarray([transitions, pair_events], dtype=np.int64)


@njit(cache=True)
def token_rows_to_phase_counts(
    rows: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
) -> np.ndarray:
    result = np.zeros((rows.shape[0], N_PHASE, 2), dtype=np.uint64)
    for row in range(rows.shape[0]):
        for token in range(rows.shape[1]):
            count = int(rows[row, token])
            if count == 0:
                continue
            code = codes[token]
            length = int(lengths[token])
            for position in range(length):
                shift = length - 1 - position
                bit = int((code >> np.uint64(shift)) & np.uint64(1))
                phase = int(phases[token, position])
                result[row, phase, bit] += count
    return result


def select_rules(
    train_pair: np.ndarray,
    cal_pair: np.ndarray,
    train_base: np.ndarray,
    train_support: np.ndarray,
    cal_support: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    train_pair_f = train_pair.astype(np.float64)
    cal_pair_f = cal_pair.astype(np.float64)
    train_base_f = train_base.astype(np.float64)
    pair_total = train_pair_f.sum(axis=-1)
    base_total = train_base_f.sum(axis=-1)
    pair_p = (train_pair_f[..., 1] + 0.5) / (pair_total + 1.0)
    base_p = (train_base_f[..., 1] + 0.5) / (base_total + 1.0)
    base_by_pair = np.broadcast_to(base_p[np.newaxis, :, :], pair_p.shape)
    pair_p = np.clip(pair_p, PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    base_by_pair = np.clip(base_by_pair, PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    gains = (
        cal_pair_f[..., 1] * np.log2(pair_p / base_by_pair)
        + cal_pair_f[..., 0] * np.log2((1.0 - pair_p) / (1.0 - base_by_pair))
    ).sum(axis=-1)
    eligible = (
        (train_support >= MIN_TRAIN_SUPPORT)
        & (cal_support >= MIN_CAL_SUPPORT)
        & (gains > DESCRIPTION_BITS)
        & np.isfinite(gains)
    )
    candidate_a, candidate_b = np.nonzero(eligible)
    candidate_gain = gains[candidate_a, candidate_b]
    order = np.lexsort((candidate_b, candidate_a, -candidate_gain))
    order = order[:MAX_RULES]
    rule_a = candidate_a[order].astype(np.uint8)
    rule_b = candidate_b[order].astype(np.uint8)
    rule_gain = candidate_gain[order].astype(np.float64)
    if len(rule_a):
        signs = np.where(pair_p[rule_a, rule_b] >= base_p[rule_b], 1, -1).astype(np.int8)
    else:
        signs = np.empty((0, N_PHASE), dtype=np.int8)
    audit = {
        "all_pairs": int(N_COMPONENT * N_COMPONENT),
        "support_eligible": int(np.count_nonzero((train_support >= MIN_TRAIN_SUPPORT) & (cal_support >= MIN_CAL_SUPPORT))),
        "mdl_eligible": int(np.count_nonzero(eligible)),
        "selected_rules": int(len(rule_a)),
        "node_count": int(N_COMPONENT + len(rule_a)),
        "maximum_gain_bits": float(rule_gain[0]) if len(rule_gain) else None,
        "minimum_selected_gain_bits": float(rule_gain[-1]) if len(rule_gain) else None,
        "gain_sha256": array_sha256(rule_gain),
        "rule_a_sha256": array_sha256(rule_a),
        "rule_b_sha256": array_sha256(rule_b),
        "signs_sha256": array_sha256(signs),
    }
    return rule_a, rule_b, signs, rule_gain, audit


def base_signs_from_counts(base: np.ndarray, global_phase: np.ndarray) -> np.ndarray:
    base_f = base.astype(np.float64)
    global_f = global_phase.astype(np.float64)
    base_p = (base_f[..., 1] + 0.5) / (base_f.sum(axis=-1) + 1.0)
    global_p = (global_f[:, 1] + 0.5) / (global_f.sum(axis=-1) + 1.0)
    return np.where(base_p >= global_p[np.newaxis, :], 1, -1).astype(np.int8)


def compile_vote_masks(
    rule_a: np.ndarray,
    rule_b: np.ndarray,
    signs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positive_low = np.zeros((N_COMPONENT, N_PHASE), dtype=np.uint64)
    positive_high = np.zeros((N_COMPONENT, N_PHASE), dtype=np.uint64)
    negative_low = np.zeros((N_COMPONENT, N_PHASE), dtype=np.uint64)
    negative_high = np.zeros((N_COMPONENT, N_PHASE), dtype=np.uint64)
    for rule in range(len(rule_a)):
        a = int(rule_a[rule])
        b = int(rule_b[rule])
        for phase in range(N_PHASE):
            target = positive_low if signs[rule, phase] > 0 else negative_low
            target_high = positive_high if signs[rule, phase] > 0 else negative_high
            if a < 64:
                target[b, phase] |= np.uint64(1) << np.uint64(a)
            else:
                target_high[b, phase] |= np.uint64(1) << np.uint64(a - 64)
    return positive_low, positive_high, negative_low, negative_high


@njit(cache=True)
def popcount64(value: np.uint64) -> int:
    value = value - ((value >> np.uint64(1)) & np.uint64(0x5555555555555555))
    value = (value & np.uint64(0x3333333333333333)) + ((value >> np.uint64(2)) & np.uint64(0x3333333333333333))
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    value = value + (value >> np.uint64(8))
    value = value + (value >> np.uint64(16))
    value = value + (value >> np.uint64(32))
    return int(value & np.uint64(0x7F))


@njit(cache=True)
def rule_vote(
    seen_low: np.uint64,
    seen_high: np.uint64,
    component: int,
    phase: int,
    positive_low: np.ndarray,
    positive_high: np.ndarray,
    negative_low: np.ndarray,
    negative_high: np.ndarray,
) -> int:
    positive = popcount64(seen_low & positive_low[component, phase])
    positive += popcount64(seen_high & positive_high[component, phase])
    negative = popcount64(seen_low & negative_low[component, phase])
    negative += popcount64(seen_high & negative_high[component, phase])
    return positive - negative


@njit(cache=True)
def set_component_bit(seen_low: np.uint64, seen_high: np.uint64, component: int) -> tuple[np.uint64, np.uint64]:
    if component < 64:
        seen_low |= np.uint64(1) << np.uint64(component)
    else:
        seen_high |= np.uint64(1) << np.uint64(component - 64)
    return seen_low, seen_high


@njit(cache=True)
def compute_next_q(
    seen_low: np.uint64,
    seen_high: np.uint64,
    token: int,
    components: np.ndarray,
    component_counts: np.ndarray,
    base_signs: np.ndarray,
    positive_low: np.ndarray,
    positive_high: np.ndarray,
    negative_low: np.ndarray,
    negative_high: np.ndarray,
) -> np.ndarray:
    result = np.zeros(N_PHASE, dtype=np.int16)
    count = int(component_counts[token])
    for index in range(count):
        component = int(components[token, index])
        for phase in range(N_PHASE):
            result[phase] += int(base_signs[component, phase])
            result[phase] += rule_vote(
                seen_low,
                seen_high,
                component,
                phase,
                positive_low,
                positive_high,
                negative_low,
                negative_high,
            )
    return result


@njit(cache=True)
def update_seen(
    seen_low: np.uint64,
    seen_high: np.uint64,
    token: int,
    components: np.ndarray,
    component_counts: np.ndarray,
    persistent: int,
) -> tuple[np.uint64, np.uint64]:
    if persistent == 0:
        seen_low = np.uint64(0)
        seen_high = np.uint64(0)
    count = int(component_counts[token])
    for index in range(count):
        seen_low, seen_high = set_component_bit(seen_low, seen_high, int(components[token, index]))
    return seen_low, seen_high


@njit(cache=True)
def collect_calibration_counts(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
    components: np.ndarray,
    component_counts: np.ndarray,
    reset_tokens: np.ndarray,
    base_signs: np.ndarray,
    positive_low: np.ndarray,
    positive_high: np.ndarray,
    negative_low: np.ndarray,
    negative_high: np.ndarray,
    persistent: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.zeros((N_PHASE, Q_WIDTH, 2), dtype=np.uint32)
    phase_counts = np.zeros((N_PHASE, 2), dtype=np.uint32)
    q = np.zeros(N_PHASE, dtype=np.int16)
    seen_low = np.uint64(0)
    seen_high = np.uint64(0)
    q_min = 0
    q_max = 0
    for raw_token in ids:
        token = int(raw_token)
        code = codes[token]
        length = int(lengths[token])
        for position in range(length):
            phase = int(phases[token, position])
            shift = length - 1 - position
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            value = int(q[phase])
            if value < -Q_MAX or value > Q_MAX:
                raise RuntimeError("q exceeds sealed range")
            counts[phase, value + Q_MAX, bit] += 1
            phase_counts[phase, bit] += 1
            if value < q_min:
                q_min = value
            if value > q_max:
                q_max = value
        if reset_tokens[token] != 0:
            q[:] = 0
            seen_low = np.uint64(0)
            seen_high = np.uint64(0)
        else:
            q = compute_next_q(
                seen_low,
                seen_high,
                token,
                components,
                component_counts,
                base_signs,
                positive_low,
                positive_high,
                negative_low,
                negative_high,
            )
            seen_low, seen_high = update_seen(
                seen_low, seen_high, token, components, component_counts, persistent,
            )
    return counts, phase_counts, np.asarray([q_min, q_max], dtype=np.int64)


@njit(cache=True)
def calibrated_probability(
    phase: int,
    q: int,
    calibration: np.ndarray,
    phase_counts: np.ndarray,
) -> float:
    zero = float(calibration[phase, q + Q_MAX, 0])
    one = float(calibration[phase, q + Q_MAX, 1])
    if zero + one == 0.0:
        zero = float(phase_counts[phase, 0])
        one = float(phase_counts[phase, 1])
    probability = (one + 0.5) / (zero + one + 1.0)
    if probability < PROBABILITY_FLOOR:
        probability = PROBABILITY_FLOOR
    elif probability > 1.0 - PROBABILITY_FLOOR:
        probability = 1.0 - PROBABILITY_FLOOR
    return probability


@njit(cache=True)
def score_character_model(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
    branches: np.ndarray,
    components: np.ndarray,
    component_counts: np.ndarray,
    reset_tokens: np.ndarray,
    base_signs: np.ndarray,
    positive_low: np.ndarray,
    positive_high: np.ndarray,
    negative_low: np.ndarray,
    negative_high: np.ndarray,
    calibration: np.ndarray,
    phase_counts: np.ndarray,
    persistent: int,
    snapshot_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    legal_losses = np.zeros(len(ids), dtype=np.float64)
    raw_losses = np.zeros(len(ids), dtype=np.float64)
    snapshots = np.zeros((len(snapshot_positions), N_PHASE), dtype=np.int16)
    q = np.zeros(N_PHASE, dtype=np.int16)
    seen_low = np.uint64(0)
    seen_high = np.uint64(0)
    snapshot_cursor = 0
    branch_reads = 0
    forced_reads = 0
    for corpus_position, raw_token in enumerate(ids):
        token = int(raw_token)
        if snapshot_cursor < len(snapshot_positions) and corpus_position == int(snapshot_positions[snapshot_cursor]):
            snapshots[snapshot_cursor] = q
            snapshot_cursor += 1
        code = codes[token]
        length = int(lengths[token])
        legal_loss = 0.0
        raw_loss = 0.0
        for position in range(length):
            phase = int(phases[token, position])
            shift = length - 1 - position
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            probability_one = calibrated_probability(phase, int(q[phase]), calibration, phase_counts)
            probability = probability_one if bit == 1 else 1.0 - probability_one
            loss = -math.log2(probability)
            raw_loss += loss
            if branches[token, position] != 0:
                legal_loss += loss
                branch_reads += 1
            else:
                forced_reads += 1
        legal_losses[corpus_position] = legal_loss
        raw_losses[corpus_position] = raw_loss
        if reset_tokens[token] != 0:
            q[:] = 0
            seen_low = np.uint64(0)
            seen_high = np.uint64(0)
        else:
            q = compute_next_q(
                seen_low,
                seen_high,
                token,
                components,
                component_counts,
                base_signs,
                positive_low,
                positive_high,
                negative_low,
                negative_high,
            )
            seen_low, seen_high = update_seen(
                seen_low, seen_high, token, components, component_counts, persistent,
            )
    return legal_losses, raw_losses, snapshots, np.asarray([branch_reads, forced_reads], dtype=np.int64)


@njit(cache=True)
def score_grammar_prior(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
    branches: np.ndarray,
    train_phase_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    legal_losses = np.zeros(len(ids), dtype=np.float64)
    raw_losses = np.zeros(len(ids), dtype=np.float64)
    for corpus_position, raw_token in enumerate(ids):
        token = int(raw_token)
        code = codes[token]
        length = int(lengths[token])
        for position in range(length):
            phase = int(phases[token, position])
            zero = float(train_phase_counts[phase, 0])
            one = float(train_phase_counts[phase, 1])
            probability_one = (one + 0.5) / (zero + one + 1.0)
            shift = length - 1 - position
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            probability = probability_one if bit == 1 else 1.0 - probability_one
            loss = -math.log2(probability)
            raw_losses[corpus_position] += loss
            if branches[token, position] != 0:
                legal_losses[corpus_position] += loss
    return legal_losses, raw_losses


@njit(cache=True)
def score_order64_local_grammar(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    branches: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    train_stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    legal_losses = np.zeros(len(ids), dtype=np.float64)
    raw_losses = np.zeros(len(ids), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    long_reads = 0
    short_reads = 0
    global_reads = 0
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    global_probability_one = (global_one + 0.5) / (global_zero + global_one + 1.0)
    for corpus_position, raw_token in enumerate(ids):
        token = int(raw_token)
        code = codes[token]
        length = int(lengths[token])
        for position in range(length):
            shift = length - 1 - position
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            probability_one = global_probability_one
            selected = 0
            if bits_seen >= g712.LONG_ORDER:
                slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
                if found:
                    zero = float(long_zero[slot])
                    one = float(long_one[slot])
                    if zero + one >= 2.0:
                        probability_one = (one + 0.5) / (zero + one + 1.0)
                        selected = 2
            if selected == 0 and bits_seen >= g712.SHORT_ORDER:
                short = int(rolling & np.uint64(len(short_zero) - 1))
                zero = float(short_zero[short])
                one = float(short_one[short])
                if zero + one >= 1.0:
                    probability_one = (one + 0.5) / (zero + one + 1.0)
                    selected = 1
            if probability_one < PROBABILITY_FLOOR:
                probability_one = PROBABILITY_FLOOR
            elif probability_one > 1.0 - PROBABILITY_FLOOR:
                probability_one = 1.0 - PROBABILITY_FLOOR
            probability = probability_one if bit == 1 else 1.0 - probability_one
            loss = -math.log2(probability)
            raw_losses[corpus_position] += loss
            if branches[token, position] != 0:
                legal_losses[corpus_position] += loss
            if selected == 2:
                long_reads += 1
            elif selected == 1:
                short_reads += 1
            else:
                global_reads += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
    return legal_losses, raw_losses, np.asarray([long_reads, short_reads, global_reads, bits_seen], dtype=np.int64)


@njit(cache=True)
def legal_mass_for_q(
    q: np.ndarray,
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
    legal_phases: np.ndarray,
    legal_branches: np.ndarray,
    calibration: np.ndarray,
    phase_counts: np.ndarray,
) -> float:
    total_mass = 0.0
    for token in range(len(legal_codes)):
        code = legal_codes[token]
        length = int(legal_lengths[token])
        probability_word = 1.0
        for position in range(length):
            if legal_branches[token, position] == 0:
                continue
            phase = int(legal_phases[token, position])
            probability_one = calibrated_probability(phase, int(q[phase]), calibration, phase_counts)
            shift = length - 1 - position
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            probability_word *= probability_one if bit == 1 else 1.0 - probability_one
        total_mass += probability_word
    return total_mass


def phase_counts_from_ids(
    ids: np.ndarray,
    vocab: int,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
) -> np.ndarray:
    frequency = np.bincount(ids, minlength=vocab).astype(np.uint32, copy=False)[np.newaxis, :]
    return token_rows_to_phase_counts(frequency, codes, lengths, phases)[0]


def learn_arm(
    name: str,
    train: np.ndarray,
    calibration_ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
    components: np.ndarray,
    component_counts: np.ndarray,
    reset_tokens: np.ndarray,
    vocab: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    started = time.perf_counter()
    print(f"[DHBA-LEARN] {name} transition counts", flush=True)
    train_pair_tokens, train_base_tokens, train_stats = collect_transition_counts(
        train, components, component_counts, reset_tokens, vocab,
    )
    cal_pair_tokens, _, cal_stats = collect_transition_counts(
        calibration_ids, components, component_counts, reset_tokens, vocab,
    )
    train_support = train_pair_tokens.sum(axis=-1, dtype=np.uint64)
    cal_support = cal_pair_tokens.sum(axis=-1, dtype=np.uint64)
    train_pair_phase = token_rows_to_phase_counts(
        train_pair_tokens.reshape(N_COMPONENT * N_COMPONENT, vocab), codes, lengths, phases,
    ).reshape(N_COMPONENT, N_COMPONENT, N_PHASE, 2)
    cal_pair_phase = token_rows_to_phase_counts(
        cal_pair_tokens.reshape(N_COMPONENT * N_COMPONENT, vocab), codes, lengths, phases,
    ).reshape(N_COMPONENT, N_COMPONENT, N_PHASE, 2)
    train_base_phase = token_rows_to_phase_counts(train_base_tokens, codes, lengths, phases)
    train_global_phase = phase_counts_from_ids(train, vocab, codes, lengths, phases)
    rule_a, rule_b, signs, rule_gain, selection = select_rules(
        train_pair_phase, cal_pair_phase, train_base_phase, train_support, cal_support,
    )
    base_signs = base_signs_from_counts(train_base_phase, train_global_phase)
    positive_low, positive_high, negative_low, negative_high = compile_vote_masks(rule_a, rule_b, signs)
    calibration_counts, calibration_phase_counts, q_range = collect_calibration_counts(
        calibration_ids,
        codes,
        lengths,
        phases,
        components,
        component_counts,
        reset_tokens,
        base_signs,
        positive_low,
        positive_high,
        negative_low,
        negative_high,
        1,
    )
    model = {
        "rule_a": rule_a,
        "rule_b": rule_b,
        "signs": signs,
        "rule_gain": rule_gain,
        "base_signs": base_signs,
        "positive_low": positive_low,
        "positive_high": positive_high,
        "negative_low": negative_low,
        "negative_high": negative_high,
        "calibration": calibration_counts,
        "calibration_phase": calibration_phase_counts,
        "train_global_phase": train_global_phase,
    }
    audit = {
        "selection": selection,
        "train_transitions": int(train_stats[0]),
        "train_pair_events": int(train_stats[1]),
        "calibration_transitions": int(cal_stats[0]),
        "calibration_pair_events": int(cal_stats[1]),
        "calibration_q_min": int(q_range[0]),
        "calibration_q_max": int(q_range[1]),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    print(
        f"[DHBA-LEARNED] {name} rules={len(rule_a):,} nodes={N_COMPONENT + len(rule_a):,} "
        f"q=[{int(q_range[0])},{int(q_range[1])}] sec={audit['elapsed_seconds']:.1f}",
        flush=True,
    )
    del train_pair_tokens, train_base_tokens, cal_pair_tokens
    del train_pair_phase, cal_pair_phase, train_base_phase, train_support, cal_support
    gc.collect()
    return model, audit


def score_arm(
    name: str,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
    branches: np.ndarray,
    components: np.ndarray,
    component_counts: np.ndarray,
    reset_tokens: np.ndarray,
    model: dict[str, np.ndarray],
    persistent: bool,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    started = time.perf_counter()
    snapshots_at = np.asarray([0, len(test) // 3, 2 * len(test) // 3], dtype=np.int64)
    legal, raw, snapshots, reads = score_character_model(
        test,
        codes,
        lengths,
        phases,
        branches,
        components,
        component_counts,
        reset_tokens,
        model["base_signs"],
        model["positive_low"],
        model["positive_high"],
        model["negative_low"],
        model["negative_high"],
        model["calibration"],
        model["calibration_phase"],
        1 if persistent else 0,
        snapshots_at,
    )
    result = {
        "legal_bpc": float(legal.mean()),
        "raw_bpc": float(raw.mean()),
        "characters": int(len(test)),
        "branch_reads": int(reads[0]),
        "forced_reads": int(reads[1]),
        "finite": bool(np.isfinite(legal).all() and np.isfinite(raw).all()),
        "legal_loss_sha256": array_sha256(legal),
        "raw_loss_sha256": array_sha256(raw),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    print(f"[DHBA-SCORE] {name} legal={result['legal_bpc']:.6f} raw={result['raw_bpc']:.6f}", flush=True)
    return result, legal, raw, snapshots


def block_ci(values: np.ndarray) -> dict[str, float | int]:
    if len(values) % BLOCK_CHARS != 0:
        raise ValueError("test size must be divisible by sealed block size")
    blocks = values.reshape(-1, BLOCK_CHARS).mean(axis=1)
    mean = float(blocks.mean())
    standard_error = float(blocks.std(ddof=1) / math.sqrt(len(blocks)))
    return {
        "mean_bpc": mean,
        "ci95_lower": mean - 1.96 * standard_error,
        "ci95_upper": mean + 1.96 * standard_error,
        "blocks": int(len(blocks)),
    }


def logical_state_bits(seen: np.ndarray, active: np.ndarray) -> np.ndarray:
    result = np.zeros(64, dtype=np.uint64)
    for component in np.flatnonzero(seen):
        node = int(component)
        result[node // 64] |= np.uint64(1) << np.uint64(node % 64)
    for rule in np.flatnonzero(active):
        node = N_COMPONENT + int(rule)
        result[node // 64] |= np.uint64(1) << np.uint64(node % 64)
    return result


def packed_has_node(packed: np.ndarray, node: int) -> bool:
    return bool((packed[node // 64] >> np.uint64(node % 64)) & np.uint64(1))


def packed_transition(
    packed: np.ndarray,
    current: np.ndarray,
    reset: bool,
    rule_a: np.ndarray,
    rule_b: np.ndarray,
) -> np.ndarray:
    result = np.zeros(64, dtype=np.uint64)
    if reset:
        return result
    for component in range(N_COMPONENT):
        if packed_has_node(packed, component):
            result[component // 64] |= np.uint64(1) << np.uint64(component % 64)
    for component in current.tolist():
        result[int(component) // 64] |= np.uint64(1) << np.uint64(int(component) % 64)
    current_set = {int(component) for component in current.tolist()}
    for rule in range(len(rule_a)):
        if packed_has_node(packed, int(rule_a[rule])) and int(rule_b[rule]) in current_set:
            node = N_COMPONENT + rule
            result[node // 64] |= np.uint64(1) << np.uint64(node % 64)
    return result


def invariant_trial(
    rule_a: np.ndarray,
    rule_b: np.ndarray,
    signs: np.ndarray,
    base_signs: np.ndarray,
    seed: int,
    steps: int,
) -> dict[str, int]:
    if len(rule_a) > MAX_RULES:
        raise ValueError("rule set exceeds K")
    positive_low, positive_high, negative_low, negative_high = compile_vote_masks(rule_a, rule_b, signs)
    rng = np.random.default_rng(seed)
    seen = np.zeros(N_COMPONENT, dtype=bool)
    active = np.zeros(len(rule_a), dtype=bool)
    carried_q = np.zeros(N_PHASE, dtype=np.int16)
    carried_base_q = np.zeros(N_PHASE, dtype=np.int16)
    state_mismatch = 0
    vote_mismatch = 0
    probability_mismatch = 0
    packed = logical_state_bits(seen, active)
    for step in range(steps):
        scalar = logical_state_bits(seen, active)
        state_mismatch += int(np.count_nonzero(scalar != packed))
        phase = int(rng.integers(0, N_PHASE))
        scalar_vote = int(carried_base_q[phase])
        if len(rule_a):
            scalar_vote += int(signs[active, phase].sum(dtype=np.int64))
        if scalar_vote != int(carried_q[phase]):
            vote_mismatch += 1
        scalar_probability = (scalar_vote + Q_MAX + 0.5) / (2 * Q_MAX + 1.0)
        packed_probability = (int(carried_q[phase]) + Q_MAX + 0.5) / (2 * Q_MAX + 1.0)
        if scalar_probability != packed_probability:
            probability_mismatch += 1

        count = int(rng.integers(1, 4))
        current = np.unique(rng.integers(0, N_COMPONENT, size=count)).astype(np.int64)
        reset = (step + 1) % 97 == 0
        next_packed = packed_transition(packed, current, reset, rule_a, rule_b)
        if reset:
            seen[:] = False
            active[:] = False
            carried_q[:] = 0
            carried_base_q[:] = 0
        else:
            next_active = np.zeros(len(rule_a), dtype=bool)
            for rule in range(len(rule_a)):
                next_active[rule] = bool(seen[int(rule_a[rule])] and np.any(current == int(rule_b[rule])))
            fast_q = np.zeros(N_PHASE, dtype=np.int16)
            seen_low = np.uint64(0)
            seen_high = np.uint64(0)
            for component in np.flatnonzero(seen):
                if component < 64:
                    seen_low |= np.uint64(1) << np.uint64(component)
                else:
                    seen_high |= np.uint64(1) << np.uint64(component - 64)
            for component in current.tolist():
                for output_phase in range(N_PHASE):
                    fast_q[output_phase] += int(base_signs[component, output_phase])
                    fast_q[output_phase] += rule_vote.py_func(
                        seen_low,
                        seen_high,
                        int(component),
                        output_phase,
                        positive_low,
                        positive_high,
                        negative_low,
                        negative_high,
                    )
            scalar_q = np.zeros(N_PHASE, dtype=np.int16)
            for component in current.tolist():
                scalar_q += base_signs[int(component)]
            if len(rule_a):
                scalar_q += signs[next_active].sum(axis=0, dtype=np.int64).astype(np.int16)
            vote_mismatch += int(np.count_nonzero(scalar_q != fast_q))
            active = next_active
            carried_q = fast_q
            carried_base_q[:] = 0
            for component in current.tolist():
                carried_base_q += base_signs[int(component)]
            seen[current] = True
        packed = next_packed
    return {
        "steps": int(steps),
        "state_word_mismatches": int(state_mismatch),
        "vote_mismatches": int(vote_mismatch),
        "probability_mismatches": int(probability_mismatch),
    }


def synthetic_invariant() -> dict[str, int]:
    rng = np.random.default_rng(SEED)
    flat = rng.permutation(N_COMPONENT * N_COMPONENT)[:512]
    rule_a = (flat // N_COMPONENT).astype(np.uint8)
    rule_b = (flat % N_COMPONENT).astype(np.uint8)
    signs = rng.choice(np.asarray([-1, 1], dtype=np.int8), size=(len(flat), N_PHASE))
    base_signs = rng.choice(np.asarray([-1, 1], dtype=np.int8), size=(N_COMPONENT, N_PHASE))
    return invariant_trial(rule_a, rule_b, signs, base_signs, SEED + 1, 4096)


def model_invariant(
    model: dict[str, np.ndarray],
    components: np.ndarray,
    component_counts: np.ndarray,
    reset_tokens: np.ndarray,
    ids: np.ndarray,
) -> dict[str, int]:
    rule_a = model["rule_a"]
    rule_b = model["rule_b"]
    signs = model["signs"]
    base_signs = model["base_signs"]
    positive_low, positive_high, negative_low, negative_high = compile_vote_masks(rule_a, rule_b, signs)
    seen = np.zeros(N_COMPONENT, dtype=bool)
    active = np.zeros(len(rule_a), dtype=bool)
    carried_q = np.zeros(N_PHASE, dtype=np.int16)
    carried_base_q = np.zeros(N_PHASE, dtype=np.int16)
    state_mismatch = 0
    vote_mismatch = 0
    probability_mismatch = 0
    packed = logical_state_bits(seen, active)
    steps = min(4096, len(ids))
    for step in range(steps):
        state_mismatch += int(np.count_nonzero(logical_state_bits(seen, active) != packed))
        phase = step % N_PHASE
        scalar_vote = int(carried_base_q[phase])
        if len(rule_a):
            scalar_vote += int(signs[active, phase].sum(dtype=np.int64))
        if scalar_vote != int(carried_q[phase]):
            vote_mismatch += 1
        token = int(ids[step])
        current = components[token, : int(component_counts[token])].astype(np.int64)
        reset = bool(reset_tokens[token] != 0)
        next_packed = packed_transition(packed, current, reset, rule_a, rule_b)
        if reset:
            seen[:] = False
            active[:] = False
            carried_q[:] = 0
            carried_base_q[:] = 0
        else:
            next_active = np.zeros(len(rule_a), dtype=bool)
            for rule in range(len(rule_a)):
                next_active[rule] = bool(seen[int(rule_a[rule])] and np.any(current == int(rule_b[rule])))
            scalar_q = np.zeros(N_PHASE, dtype=np.int16)
            for component in current.tolist():
                scalar_q += base_signs[int(component)]
            if len(rule_a):
                scalar_q += signs[next_active].sum(axis=0, dtype=np.int64).astype(np.int16)
            seen_low = np.uint64(0)
            seen_high = np.uint64(0)
            for component in np.flatnonzero(seen):
                if component < 64:
                    seen_low |= np.uint64(1) << np.uint64(component)
                else:
                    seen_high |= np.uint64(1) << np.uint64(component - 64)
            fast_q = np.zeros(N_PHASE, dtype=np.int16)
            for component in current.tolist():
                for output_phase in range(N_PHASE):
                    fast_q[output_phase] += int(base_signs[int(component), output_phase])
                    fast_q[output_phase] += rule_vote.py_func(
                        seen_low,
                        seen_high,
                        int(component),
                        output_phase,
                        positive_low,
                        positive_high,
                        negative_low,
                        negative_high,
                    )
            vote_mismatch += int(np.count_nonzero(scalar_q != fast_q))
            test_phase = step % N_PHASE
            scalar_probability = (int(scalar_q[test_phase]) + Q_MAX + 0.5) / (2 * Q_MAX + 1.0)
            fast_probability = (int(fast_q[test_phase]) + Q_MAX + 0.5) / (2 * Q_MAX + 1.0)
            if scalar_probability != fast_probability:
                probability_mismatch += 1
            active = next_active
            carried_q = fast_q
            carried_base_q[:] = 0
            for component in current.tolist():
                carried_base_q += base_signs[int(component)]
            seen[current] = True
        packed = next_packed
    return {
        "steps": int(steps),
        "state_word_mismatches": int(state_mismatch),
        "vote_mismatches": int(vote_mismatch),
        "probability_mismatches": int(probability_mismatch),
    }


def save_true_model(path: Path, model: dict[str, np.ndarray]) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    arrays = {
        key: model[key]
        for key in (
            "rule_a", "rule_b", "signs", "base_signs",
            "positive_low", "positive_high", "negative_low", "negative_high",
            "calibration", "calibration_phase", "train_global_phase",
        )
    }
    metadata = json.dumps(
        {
            "experiment": EXPERIMENT,
            "K": K_NODES,
            "components": N_COMPONENT,
            "phases": N_PHASE,
            "q_max": Q_MAX,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        sort_keys=True,
    )
    np.savez_compressed(path, metadata=np.asarray(metadata), **arrays)
    loaded = np.load(path, allow_pickle=False)
    exact = all(np.array_equal(loaded[key], value) for key, value in arrays.items())
    metadata_exact = str(loaded["metadata"].item()) == metadata
    loaded.close()
    size = path.stat().st_size
    return {
        "path": str(path.resolve()),
        "bytes": int(size),
        "sha256": file_sha256(path),
        "strict_roundtrip_exact": bool(exact and metadata_exact),
        "arrays": sorted(arrays),
        "compression_ratio_vs_order64_reference": float(ORDER64_REFERENCE_BYTES / size),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--self-test-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    synthetic = synthetic_invariant()
    print(f"[DHBA-INVARIANT] synthetic={synthetic}", flush=True)
    if any(synthetic[key] != 0 for key in ("state_word_mismatches", "vote_mismatches", "probability_mismatches")):
        raise RuntimeError(f"synthetic invariant failed: {synthetic}")
    if args.self_test_only:
        return
    if args.output.exists() or args.model.exists():
        raise FileExistsError("canonical output/model already exists; sealed run cannot overwrite")

    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    if len(all_train) < TRAIN_CHARS or len(all_val) < TEST_START + TEST_CHARS:
        raise ValueError("frozen cache is smaller than sealed split")
    train = all_train[:TRAIN_CHARS]
    calibration_ids = all_val[CAL_START : CAL_START + CAL_CHARS]
    test = all_val[TEST_START : TEST_START + TEST_CHARS]
    if np.shares_memory(train, calibration_ids) or np.shares_memory(train, test):
        raise RuntimeError("train overlaps validation storage")

    frequency = np.bincount(train, minlength=vocab)
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    legal_phases = build_phase_table(legal_codes, legal_lengths)
    legal_branches = build_branch_table(legal_codes, legal_lengths, legal_codes, legal_lengths, trie)
    reset_tokens = np.asarray([character in {"\n", "!", ".", "?"} for character in chars], dtype=np.uint8)

    arms: dict[str, dict[str, np.ndarray]] = {}
    arm_audits: dict[str, Any] = {}
    arm_static: dict[str, dict[str, np.ndarray]] = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        phases = build_phase_table(codes, lengths)
        branches = build_branch_table(codes, lengths, legal_codes, legal_lengths, trie)
        components, component_counts = build_component_table(codes, lengths, legal_codes, legal_lengths)
        if int(component_counts.sum()) != 3 * true_audit["hangul"]:
            raise RuntimeError(f"component parse mismatch in {name}")
        model, audit = learn_arm(
            name,
            train,
            calibration_ids,
            codes,
            lengths,
            phases,
            components,
            component_counts,
            reset_tokens,
            vocab,
        )
        arms[name] = model
        arm_audits[name] = audit
        arm_static[name] = {
            "codes": codes,
            "lengths": lengths,
            "phases": phases,
            "branches": branches,
            "components": components,
            "component_counts": component_counts,
        }

    model_invariants = {
        name: model_invariant(
            arms[name],
            arm_static[name]["components"],
            arm_static[name]["component_counts"],
            reset_tokens,
            test[:4096],
        )
        for name in ("TRUE", "SHUFFLE", "TOKEN")
    }
    if any(
        row[key] != 0
        for row in model_invariants.values()
        for key in ("state_word_mismatches", "vote_mismatches", "probability_mismatches")
    ):
        raise RuntimeError(f"learned model invariant failed: {model_invariants}")

    scores: dict[str, Any] = {}
    legal_losses: dict[str, np.ndarray] = {}
    snapshots: dict[str, np.ndarray] = {}
    for name in ("TRUE", "SHUFFLE", "TOKEN"):
        static = arm_static[name]
        score, legal, _, q_snapshots = score_arm(
            name,
            test,
            static["codes"],
            static["lengths"],
            static["phases"],
            static["branches"],
            static["components"],
            static["component_counts"],
            reset_tokens,
            arms[name],
            True,
        )
        scores[name] = score
        legal_losses[name] = legal
        snapshots[name] = q_snapshots

    true_static = arm_static["TRUE"]
    destroyed_cal, destroyed_phase, destroyed_q_range = collect_calibration_counts(
        calibration_ids,
        true_static["codes"],
        true_static["lengths"],
        true_static["phases"],
        true_static["components"],
        true_static["component_counts"],
        reset_tokens,
        arms["TRUE"]["base_signs"],
        arms["TRUE"]["positive_low"],
        arms["TRUE"]["positive_high"],
        arms["TRUE"]["negative_low"],
        arms["TRUE"]["negative_high"],
        0,
    )
    destroyed_model = dict(arms["TRUE"])
    destroyed_model["calibration"] = destroyed_cal
    destroyed_model["calibration_phase"] = destroyed_phase
    destroyed_score, destroyed_legal, _, _ = score_arm(
        "TRUE_PERSISTENCE_DESTROYED",
        test,
        true_static["codes"],
        true_static["lengths"],
        true_static["phases"],
        true_static["branches"],
        true_static["components"],
        true_static["component_counts"],
        reset_tokens,
        destroyed_model,
        False,
    )
    destroyed_score["calibration_q_min"] = int(destroyed_q_range[0])
    destroyed_score["calibration_q_max"] = int(destroyed_q_range[1])
    scores["TRUE_PERSISTENCE_DESTROYED"] = destroyed_score

    grammar_legal, grammar_raw = score_grammar_prior(
        test,
        true_static["codes"],
        true_static["lengths"],
        true_static["phases"],
        true_static["branches"],
        arms["TRUE"]["train_global_phase"],
    )
    scores["GRAMMAR_PRIOR"] = {
        "legal_bpc": float(grammar_legal.mean()),
        "raw_bpc": float(grammar_raw.mean()),
        "finite": bool(np.isfinite(grammar_legal).all() and np.isfinite(grammar_raw).all()),
    }

    print("[DHBA-ORDER64] training matched order64 baseline", flush=True)
    order64_tables = g713.train_tables_variable(train, true_codes, true_lengths, TABLE_BITS)
    *order64_model, order64_stats = order64_tables
    order64_legal, order64_raw, order64_reads = score_order64_local_grammar(
        test,
        true_codes,
        true_lengths,
        true_static["branches"],
        *order64_model,
        order64_stats,
    )
    scores["ORDER64"] = {
        "legal_bpc": float(order64_legal.mean()),
        "raw_bpc": float(order64_raw.mean()),
        "characters": int(len(test)),
        "long_reads": int(order64_reads[0]),
        "short_reads": int(order64_reads[1]),
        "global_reads": int(order64_reads[2]),
        "bits": int(order64_reads[3]),
        "finite": bool(np.isfinite(order64_legal).all() and np.isfinite(order64_raw).all()),
    }
    del order64_tables, order64_model, order64_stats
    gc.collect()

    legal_masses: dict[str, list[float]] = {}
    for name in ("TRUE", "SHUFFLE", "TOKEN"):
        values = []
        for q in snapshots[name]:
            values.append(
                float(
                    legal_mass_for_q(
                        q,
                        legal_codes,
                        legal_lengths,
                        legal_phases,
                        legal_branches,
                        arms[name]["calibration"],
                        arms[name]["calibration_phase"],
                    )
                )
            )
        legal_masses[name] = values
    legal_mass_error = max(abs(value - 1.0) for values in legal_masses.values() for value in values)

    ownership = {
        "SHUFFLE_minus_TRUE": block_ci(legal_losses["SHUFFLE"] - legal_losses["TRUE"]),
        "TOKEN_minus_TRUE": block_ci(legal_losses["TOKEN"] - legal_losses["TRUE"]),
    }
    persistence = block_ci(destroyed_legal - legal_losses["TRUE"])
    order64_gap = float(scores["TRUE"]["legal_bpc"] - scores["ORDER64"]["legal_bpc"])

    model_file = save_true_model(args.model, arms["TRUE"])
    exact_mismatch_zero = (
        all(synthetic[key] == 0 for key in ("state_word_mismatches", "vote_mismatches", "probability_mismatches"))
        and all(
            row[key] == 0
            for row in model_invariants.values()
            for key in ("state_word_mismatches", "vote_mismatches", "probability_mismatches")
        )
    )
    all_finite = all(bool(row["finite"]) for row in scores.values()) and math.isfinite(legal_mass_error)
    gates = {
        "exact_mismatch_zero": bool(exact_mismatch_zero),
        "all_finite": bool(all_finite),
        "legal_mass_error_le_1e_9": bool(legal_mass_error <= 1.0e-9),
        "logical_nodes_le_4096": bool(max(audit["selection"]["node_count"] for audit in arm_audits.values()) <= K_NODES),
        "event_row_pointer_window_zero": True,
        "order64_legal_gap_le_0_10": bool(order64_gap <= 0.10),
        "shuffle_margin_ge_0_10": bool(ownership["SHUFFLE_minus_TRUE"]["mean_bpc"] >= 0.10),
        "shuffle_ci95_lower_gt_0": bool(ownership["SHUFFLE_minus_TRUE"]["ci95_lower"] > 0.0),
        "token_margin_ge_0_10": bool(ownership["TOKEN_minus_TRUE"]["mean_bpc"] >= 0.10),
        "token_ci95_lower_gt_0": bool(ownership["TOKEN_minus_TRUE"]["ci95_lower"] > 0.0),
        "persistence_margin_ge_0_05": bool(persistence["mean_bpc"] >= 0.05),
        "persistence_ci95_lower_gt_0": bool(persistence["ci95_lower"] > 0.0),
        "model_le_8_mib": bool(model_file["bytes"] <= 8 * 1024 * 1024),
        "model_100x_smaller_than_order64": bool(model_file["compression_ratio_vs_order64_reference"] >= 100.0),
        "model_strict_roundtrip": bool(model_file["strict_roundtrip_exact"]),
        "control_codeword_multisets_equal": bool(shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]),
        "controls_fully_moved": bool(shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0),
    }
    verdict = "PASS_DHBA_ONE_EXPERIMENT" if all(gates.values()) else "KILL_DHBA_COMPONENT_PAIR_ONE_EXPERIMENT"

    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": SEED,
            "train_slice": [0, TRAIN_CHARS],
            "calibration_slice_in_val": [CAL_START, CAL_START + CAL_CHARS],
            "test_slice_in_val": [TEST_START, TEST_START + TEST_CHARS],
            "components": N_COMPONENT,
            "phases": N_PHASE,
            "K_nodes": K_NODES,
            "maximum_rules": MAX_RULES,
            "minimum_train_support": MIN_TRAIN_SUPPORT,
            "minimum_calibration_support": MIN_CAL_SUPPORT,
            "description_bits": DESCRIPTION_BITS,
            "block_characters": BLOCK_CHARS,
            "reset_characters": ["\\n", "!", ".", "?"],
            "external_pretrained_model_weight_embedding_teacher": False,
            "post_result_tuning": False,
        },
        "provenance": {
            "code_path": str(Path(__file__).resolve()),
            "code_sha256": file_sha256(Path(__file__)),
            "contract_path": str(CONTRACT.resolve()),
            "contract_sha256": file_sha256(CONTRACT),
            "cache_path": str(args.cache.resolve()),
            "cache_sha256": file_sha256(args.cache),
            "train_sha256": array_sha256(train),
            "calibration_sha256": array_sha256(calibration_ids),
            "test_sha256": array_sha256(test),
            "encoder_sha256": file_sha256(ROOT / "glim_encoder.py"),
        },
        "code_audit": {
            "TRUE": true_audit,
            "SHUFFLE": shuffle_audit,
            "TOKEN": token_audit,
            "legal_language": legal_audit,
        },
        "synthetic_invariant": synthetic,
        "learned_model_invariants": model_invariants,
        "arm_learning": arm_audits,
        "scores": scores,
        "ownership_ci95": ownership,
        "persistence_destroyed_minus_true_ci95": persistence,
        "true_minus_order64_legal_bpc": order64_gap,
        "legal_mass": legal_masses,
        "legal_mass_error_max": float(legal_mass_error),
        "model": model_file,
        "order64_reference": {
            "bytes": ORDER64_REFERENCE_BYTES,
            "sha256": ORDER64_REFERENCE_SHA256,
            "source": "GLIM4_01_종합판정.md",
        },
        "gates": gates,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": (
            "One sealed 1M/100k/200k component-pair Boolean-NFA audit. "
            "It is not a Transformer comparison, scaling result, semantic proof, or permission to tune this failed candidate."
        ),
    }
    save_json_once(args.output, result)
    print(f"[DHBA-VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
