#!/usr/bin/env python3
"""Integer delayed component-tape circuit outside the sealed raw order64 state."""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_AUDIT as fusion
import GLIM4_01_PARALLEL_ROLE_TAPES_LOCAL as role_source
import GLIM4_01_PHASE_TIED_PREFIX_RESIDUAL_CIRCUIT_AUDIT as phase_source
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
PARENT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_1M.json"
DESIGN = ROOT / "GLIM4_01_DELAYED_COMPONENT_TAPE_CIRCUIT_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_DELAYED_COMPONENT_TAPE_CIRCUIT_1M.json"
ORDERS = (4, 8, 12, 16)
OFFSETS = (0, 16, 272, 4368)
CONTEXTS_PER_PHASE = 69_904
PHASES = 64
BASE_BINS = 32
LOGIT_LIMIT = 8.0
DELAY = 65
BETA_PHASE = 16.0
BETA_CONTEXT = 8.0
WEIGHTS = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
SEED = 40_101_651


@njit
def expand_metadata(
    ids: np.ndarray,
    lengths: np.ndarray,
    tags: np.ndarray,
    phases_by_token: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = 0
    for token in ids:
        total += int(lengths[int(token)])
    roles = np.empty(total, dtype=np.uint8)
    payload = np.zeros(total, dtype=np.uint8)
    phases = np.empty(total, dtype=np.int16)
    cursor = 0
    for token in ids:
        index = int(token)
        length = int(lengths[index])
        for offset in range(length):
            tag = int(tags[index, offset])
            role = tag // 64
            local = tag - role * 64
            roles[cursor] = role
            phases[cursor] = phases_by_token[index, offset]
            if (
                (role == 1 and local >= 5)
                or (role == 2 and local >= 4)
                or (role == 3 and local >= 5)
            ):
                payload[cursor] = 1
            cursor += 1
    return roles, payload, phases


@njit
def probability_bin(probability: float) -> int:
    clipped = probability
    if clipped < 1e-7:
        clipped = 1e-7
    elif clipped > 1.0 - 1e-7:
        clipped = 1.0 - 1e-7
    logit = math.log(clipped / (1.0 - clipped))
    if logit <= -LOGIT_LIMIT:
        return 0
    if logit >= LOGIT_LIMIT:
        return BASE_BINS - 1
    value = int((logit + LOGIT_LIMIT) * BASE_BINS / (2.0 * LOGIT_LIMIT))
    if value < 0:
        return 0
    if value >= BASE_BINS:
        return BASE_BINS - 1
    return value


@njit
def train_circuit(
    bits: np.ndarray,
    choices: np.ndarray,
    roles: np.ndarray,
    payload_mask: np.ndarray,
    phases: np.ndarray,
    choice_probability: np.ndarray,
) -> tuple:
    phase_zero = np.zeros(PHASES, dtype=np.uint64)
    phase_one = np.zeros(PHASES, dtype=np.uint64)
    bin_zero = np.zeros((PHASES, BASE_BINS), dtype=np.uint64)
    bin_one = np.zeros((PHASES, BASE_BINS), dtype=np.uint64)
    context_zero = np.zeros(PHASES * CONTEXTS_PER_PHASE, dtype=np.uint32)
    context_one = np.zeros(PHASES * CONTEXTS_PER_PHASE, dtype=np.uint32)
    ring_role = np.zeros(DELAY, dtype=np.uint8)
    ring_payload = np.zeros(DELAY, dtype=np.uint8)
    ring_bit = np.zeros(DELAY, dtype=np.uint8)
    far_rolling = np.zeros(3, dtype=np.uint64)
    far_seen = np.zeros(3, dtype=np.int64)
    choice_index = 0
    eligible = 0
    updates = 0
    for position in range(len(bits)):
        slot = position % DELAY
        if position >= DELAY:
            old_role = int(ring_role[slot])
            if old_role >= 1 and old_role <= 3 and ring_payload[slot] == 1:
                tape = old_role - 1
                far_rolling[tape] = (
                    (far_rolling[tape] << np.uint64(1)) | np.uint64(ring_bit[slot])
                )
                far_seen[tape] += 1
        if choices[position]:
            phase = int(phases[position])
            bit = int(bits[position])
            p = float(choice_probability[choice_index])
            bucket = probability_bin(p)
            if bit == 0:
                phase_zero[phase] += 1
                bin_zero[phase, bucket] += 1
            else:
                phase_one[phase] += 1
                bin_one[phase, bucket] += 1
            role = int(roles[position])
            if role >= 1 and role <= 3:
                tape = role - 1
                if far_seen[tape] >= ORDERS[0]:
                    eligible += 1
                for level in range(4):
                    order = ORDERS[level]
                    if far_seen[tape] >= order:
                        suffix = int(far_rolling[tape] & np.uint64((1 << order) - 1))
                        index = phase * CONTEXTS_PER_PHASE + OFFSETS[level] + suffix
                        if bit == 0:
                            if context_zero[index] < np.iinfo(np.uint32).max:
                                context_zero[index] += 1
                        else:
                            if context_one[index] < np.iinfo(np.uint32).max:
                                context_one[index] += 1
                        updates += 1
            choice_index += 1
        ring_role[slot] = roles[position]
        ring_payload[slot] = payload_mask[position]
        ring_bit[slot] = bits[position]
    audit = np.asarray(
        [choice_index, eligible, updates, int(far_seen[0]), int(far_seen[1]), int(far_seen[2])],
        dtype=np.int64,
    )
    return phase_zero, phase_one, bin_zero, bin_one, context_zero, context_one, audit


@njit
def clipped_logit(probability: float) -> float:
    p = probability
    if p < 1e-7:
        p = 1e-7
    elif p > 1.0 - 1e-7:
        p = 1.0 - 1e-7
    return math.log(p / (1.0 - p))


@njit
def score_components(
    bits: np.ndarray,
    choices: np.ndarray,
    roles: np.ndarray,
    payload_mask: np.ndarray,
    phases: np.ndarray,
    choice_probability: np.ndarray,
    phase_zero: np.ndarray,
    phase_one: np.ndarray,
    bin_zero: np.ndarray,
    bin_one: np.ndarray,
    context_zero: np.ndarray,
    context_one: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = len(choice_probability)
    targets = np.empty(count, dtype=np.uint8)
    phase_ids = np.empty(count, dtype=np.int16)
    base_p = np.empty(count, dtype=np.float64)
    calibrated_p = np.empty(count, dtype=np.float64)
    far_delta = np.zeros(count, dtype=np.float64)
    ring_role = np.zeros(DELAY, dtype=np.uint8)
    ring_payload = np.zeros(DELAY, dtype=np.uint8)
    ring_bit = np.zeros(DELAY, dtype=np.uint8)
    far_rolling = np.zeros(3, dtype=np.uint64)
    far_seen = np.zeros(3, dtype=np.int64)
    choice_index = 0
    for position in range(len(bits)):
        slot = position % DELAY
        if position >= DELAY:
            old_role = int(ring_role[slot])
            if old_role >= 1 and old_role <= 3 and ring_payload[slot] == 1:
                tape = old_role - 1
                far_rolling[tape] = (
                    (far_rolling[tape] << np.uint64(1)) | np.uint64(ring_bit[slot])
                )
                far_seen[tape] += 1
        if choices[position]:
            phase = int(phases[position])
            bit = int(bits[position])
            p = float(choice_probability[choice_index])
            bucket = probability_bin(p)
            phase_total = float(phase_zero[phase] + phase_one[phase])
            phase_prior = (float(phase_one[phase]) + 0.5) / (phase_total + 1.0)
            local_zero = float(bin_zero[phase, bucket])
            local_one = float(bin_one[phase, bucket])
            local_total = local_zero + local_one
            calibrated = (local_one + BETA_PHASE * p) / (local_total + BETA_PHASE)
            context_p = phase_prior
            role = int(roles[position])
            if role >= 1 and role <= 3:
                tape = role - 1
                for level in range(4):
                    order = ORDERS[level]
                    if far_seen[tape] >= order:
                        suffix = int(far_rolling[tape] & np.uint64((1 << order) - 1))
                        index = phase * CONTEXTS_PER_PHASE + OFFSETS[level] + suffix
                        zero = float(context_zero[index])
                        one = float(context_one[index])
                        total = zero + one
                        if total > 0.0:
                            context_p = (one + BETA_CONTEXT * context_p) / (total + BETA_CONTEXT)
            targets[choice_index] = bit
            phase_ids[choice_index] = phase
            base_p[choice_index] = p
            calibrated_p[choice_index] = calibrated
            far_delta[choice_index] = clipped_logit(context_p) - clipped_logit(phase_prior)
            choice_index += 1
        ring_role[slot] = roles[position]
        ring_payload[slot] = payload_mask[position]
        ring_bit[slot] = bits[position]
    return targets, phase_ids, base_p, calibrated_p, far_delta


def make_stream(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    tags: np.ndarray,
    phases_by_token: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
) -> tuple[np.ndarray, ...]:
    bits, choices, _nodes, _anchors = base.encode_stream(ids, codes, lengths, grammar)
    roles, payload_mask, phases = expand_metadata(ids, lengths, tags, phases_by_token)
    if not (len(bits) == len(roles) == len(phases)):
        raise RuntimeError("stream metadata length mismatch")
    choice_probability = fusion.base_choice_probabilities(
        bits, choices, *base_arrays, base_stats,
    )
    return bits, choices, roles, payload_mask, phases, choice_probability


def loss_from_delta(
    targets: np.ndarray,
    calibrated_p: np.ndarray,
    far_delta: np.ndarray,
    weight: float,
) -> np.ndarray:
    logit = np.log(np.clip(calibrated_p, 1e-7, 1.0 - 1e-7) / np.clip(1.0 - calibrated_p, 1e-7, 1.0))
    value = logit + weight * far_delta
    probability = np.empty_like(value)
    positive = value >= 0.0
    probability[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exponential = np.exp(value[~positive])
    probability[~positive] = exponential / (1.0 + exponential)
    selected = np.where(targets == 1, probability, 1.0 - probability)
    return -np.log2(np.clip(selected, 1e-30, 1.0))


def base_loss(targets: np.ndarray, probability: np.ndarray) -> np.ndarray:
    selected = np.where(targets == 1, probability, 1.0 - probability)
    return -np.log2(np.clip(selected, 1e-30, 1.0))


def run_arm(
    name: str,
    base_train: np.ndarray,
    circuit_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    tags, tag_audit = role_source.codeword_tags(codes, lengths)
    phases_by_token = phase_source.phase_lookup(codes, lengths)
    print(f"[DCT-{name}] train sealed order64 and delayed circuit", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_stream = make_stream(
        circuit_train, codes, lengths, tags, phases_by_token, grammar, base_arrays, base_stats,
    )
    counts = train_circuit(*train_stream)
    *count_arrays, train_audit_raw = counts
    del train_stream
    gc.collect()

    calibration_stream = make_stream(
        calibration, codes, lengths, tags, phases_by_token, grammar, base_arrays, base_stats,
    )
    cal = score_components(*calibration_stream, *count_arrays)
    cal_targets, _cal_phases, cal_base, cal_phase, cal_far = cal
    cal_grid = np.asarray([
        loss_from_delta(cal_targets, cal_phase, cal_far, float(weight)).sum() / len(calibration)
        for weight in WEIGHTS
    ])
    selected_index = min(
        range(len(WEIGHTS)), key=lambda index: (float(cal_grid[index]), float(WEIGHTS[index]))
    )
    selected = float(WEIGHTS[selected_index])
    del calibration_stream, cal, cal_targets, _cal_phases, cal_base, cal_phase, cal_far
    gc.collect()

    test_stream = make_stream(
        test, codes, lengths, tags, phases_by_token, grammar, base_arrays, base_stats,
    )
    test_targets, test_phases, test_base, test_phase, test_far = score_components(
        *test_stream, *count_arrays,
    )
    base_choice_loss = base_loss(test_targets, test_base)
    phase_choice_loss = loss_from_delta(test_targets, test_phase, test_far, 0.0)
    full_choice_loss = loss_from_delta(test_targets, test_phase, test_far, selected)
    permutation = causal.node_permutation(test_phases, SEED + seed_offset)
    shuffled_choice_loss = loss_from_delta(
        test_targets, test_phase, test_far[permutation], selected,
    )
    choice_rate = len(test_targets) / len(test)
    nonzero = np.count_nonzero(np.abs(test_far) > 1e-12)
    occupied = np.count_nonzero((count_arrays[4] + count_arrays[5]) > 0)
    context_bytes = count_arrays[4].nbytes + count_arrays[5].nbytes
    result = {
        "arm": name,
        "selected_far_weight": selected,
        "base_choice_bpc": float(base_choice_loss.sum() / len(test)),
        "phase_only_bpc": float(phase_choice_loss.sum() / len(test)),
        "full_bpc": float(full_choice_loss.sum() / len(test)),
        "gain_over_base_bpc": float((base_choice_loss.sum() - full_choice_loss.sum()) / len(test)),
        "far_gain_over_phase_bpc": float((phase_choice_loss.sum() - full_choice_loss.sum()) / len(test)),
        "far_shuffle": causal.block_ci(shuffled_choice_loss - full_choice_loss, choice_rate),
        "calibration_bpc_by_weight": {
            str(float(weight)): float(cal_grid[index]) for index, weight in enumerate(WEIGHTS)
        },
        "test_far_active_rate": float(nonzero / max(len(test_far), 1)),
        "train_choices": int(train_audit_raw[0]),
        "train_far_eligible": int(train_audit_raw[1]),
        "train_context_updates": int(train_audit_raw[2]),
        "far_payload_bits_by_role": train_audit_raw[3:6].tolist(),
        "occupied_contexts": int(occupied),
        "context_capacity": int(PHASES * CONTEXTS_PER_PHASE),
        "context_bytes": int(context_bytes),
        "tag_audit": tag_audit,
        "finite": bool(
            np.isfinite(cal_grid).all() and np.isfinite(base_choice_loss).all()
            and np.isfinite(phase_choice_loss).all() and np.isfinite(full_choice_loss).all()
            and np.isfinite(shuffled_choice_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, count_arrays, counts
    del test_stream, test_targets, test_phases, test_base, test_phase, test_far
    del base_choice_loss, phase_choice_loss, full_choice_loss, shuffled_choice_loss
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:500_000]
    circuit_train = all_train[500_000:1_000_000]
    calibration = all_val[:12_500]
    test = all_val[12_500:25_000]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[:1_000_000], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED + 1, False,
    )
    grammar = base.LegalGrammar([char for char in chars if not g712.is_hangul(char)])
    arms: dict[str, Any] = {}
    for offset, (name, codes, lengths) in enumerate((
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    )):
        arms[name] = run_arm(
            name, base_train, circuit_train, calibration, test,
            codes, lengths, grammar, offset,
        )
    margins = {
        name: arms[name]["full_bpc"] - arms["TRUE"]["full_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "far_gain_over_phase_ge_0_01": true["far_gain_over_phase_bpc"] >= 0.01,
        "far_shuffle_ci_positive": true["far_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "sources_strictly_outside_order64": DELAY >= 65,
        "same_capacity_all_arms": len({row["context_capacity"] for row in arms.values()}) == 1,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_DELAYED_COMPONENT_TAPE_TO_REPLICATION"
        if all(gates.values()) else "KILL_DELAYED_COMPONENT_TAPE_CIRCUIT"
    )
    result = {
        "schema": "GLIM4_01_DELAYED_COMPONENT_TAPE_CIRCUIT_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "circuit_train_chars": len(circuit_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "semantic_phases": PHASES,
            "base_probability_bins": BASE_BINS,
            "far_orders": list(ORDERS),
            "far_delay_bits": DELAY,
            "contexts_per_phase": CONTEXTS_PER_PHASE,
            "weights": WEIGHTS.tolist(),
            "beta_phase": BETA_PHASE,
            "beta_context": BETA_CONTEXT,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "algorithm": {
            "state": "raw order64 plus three delayed payload-only GLIM component bit tapes",
            "learning": "integer phase-bin calibration plus hierarchical suffix 0/1 counts",
            "source_overlap_with_order64": False,
            "token_id_embedding_hidden_vector": False,
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "integer 1M circuit audit; no scale or 4-02 promotion",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_audit_sha256": provenance.sha256_file(PARENT),
            "cache_sha256": provenance.sha256_file(CACHE),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[DCT] gain={true['gain_over_base_bpc']:+.6f} "
        f"far={true['far_gain_over_phase_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
