#!/usr/bin/env python3
"""GLIM word-connection language model executed as raw bit-path transitions."""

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
import GLIM4_01_RAW_CONTEXT_TREE_MIXER_LOCAL as raw
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DESIGN = ROOT / "GLIM4_01_WORD_CONNECTION_BIT_TRANSDUCER_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_WORD_CONNECTION_BIT_TRANSDUCER_1M.json"
TABLE_BITS = 23
BLOOM_BITS = 27
PROBABILITY_K = 8.0
ALPHAS = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
PREFIX_SEED = np.uint64(0x243F6A8885A308D3)
PREFIX_POLY = np.uint64(0x9E3779B185EBCA87)
PREFIX_SALT = np.uint64(0xD6E8FEB86659FD93)
LANE_SALT = np.uint64(0xA0761D6478BD642F)
BLOOM_A = np.uint64(0xE7037ED1A0B428DB)
BLOOM_B = np.uint64(0x8EBC6AF09C88C6E3)


@njit
def prefix_step(state: np.uint64, bit: int) -> np.uint64:
    return state * PREFIX_POLY + np.uint64(bit + 1)


@njit
def finish_word(state: np.uint64, bits: int) -> np.uint64:
    value = g712.mix64(state ^ (np.uint64(bits + 1) * PREFIX_SALT))
    return np.uint64(1) if value == 0 else value


@njit
def transition_key(
    lane: int,
    prefix_state: np.uint64,
    prefix_bits: int,
    previous_one: np.uint64,
    previous_two: np.uint64,
) -> np.uint64:
    value = prefix_state ^ g712.mix64(np.uint64(prefix_bits + 1) * PREFIX_SALT)
    value ^= np.uint64(lane + 1) * LANE_SALT
    if lane >= 1:
        value ^= g712.mix64(previous_one ^ np.uint64(0x94D049BB133111EB))
    if lane >= 2:
        value ^= g712.mix64(previous_two ^ np.uint64(0xBF58476D1CE4E5B9))
    key = g712.mix64(value)
    return np.uint64(1) if key == 0 else key


@njit
def locate(keys: np.ndarray, key: np.uint64) -> tuple[int, bool]:
    mask = np.int64(len(keys) - 1)
    slot = np.int64(g712.mix64(key) & np.uint64(mask))
    for _ in range(16):
        current = keys[slot]
        if current == 0:
            return slot, False
        if current == key:
            return slot, True
        slot = (slot + np.int64(1)) & mask
    return -1, False


@njit
def bloom_seen(key: np.uint64, bloom: np.ndarray, mask: int) -> bool:
    first = int(g712.mix64(key ^ BLOOM_A) & np.uint64(mask))
    second = int(g712.mix64(key ^ BLOOM_B) & np.uint64(mask))
    word_a = first >> 6
    word_b = second >> 6
    bit_a = np.uint64(1) << np.uint64(first & 63)
    bit_b = np.uint64(1) << np.uint64(second & 63)
    result = (bloom[word_a] & bit_a) != 0 and (bloom[word_b] & bit_b) != 0
    bloom[word_a] |= bit_a
    bloom[word_b] |= bit_b
    return result


@njit
def update_entry(
    lane: int,
    key: np.uint64,
    bit: int,
    keys: np.ndarray,
    zero: np.ndarray,
    one: np.ndarray,
    bloom: np.ndarray,
    bloom_mask: int,
    stats: np.ndarray,
) -> None:
    stats[0, lane] += 1
    if lane > 0 and not bloom_seen(key, bloom, bloom_mask):
        stats[4, lane] += 1
        return
    slot, found = locate(keys, key)
    if slot < 0:
        stats[3, lane] += 1
        return
    if not found:
        keys[slot] = key
        stats[1, lane] += 1
    else:
        stats[2, lane] += 1
    if bit == 0:
        if zero[slot] < np.uint32(0xFFFFFFFF):
            zero[slot] += np.uint32(1)
    else:
        if one[slot] < np.uint32(0xFFFFFFFF):
            one[slot] += np.uint32(1)


@njit
def train_transducer(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    hangul: np.ndarray,
    hard_reset: np.ndarray,
    table_bits: int,
    bloom_bits: int,
) -> tuple:
    keys = np.zeros(1 << table_bits, dtype=np.uint64)
    zero = np.zeros(1 << table_bits, dtype=np.uint32)
    one = np.zeros(1 << table_bits, dtype=np.uint32)
    bloom = np.zeros(1 << (bloom_bits - 6), dtype=np.uint64)
    stats = np.zeros((5, 3), dtype=np.int64)
    bloom_mask = (1 << bloom_bits) - 1
    previous_one = np.uint64(0)
    previous_two = np.uint64(0)
    history_words = 0
    in_word = False
    prefix_state = PREFIX_SEED
    prefix_bits = 0
    for raw_token in ids:
        token = int(raw_token)
        if hangul[token] == 0:
            if in_word:
                word = finish_word(prefix_state, prefix_bits)
                previous_two = previous_one
                previous_one = word
                history_words = min(history_words + 1, 2)
                in_word = False
            if hard_reset[token] != 0:
                previous_one = np.uint64(0)
                previous_two = np.uint64(0)
                history_words = 0
            continue
        if not in_word:
            prefix_state = PREFIX_SEED
            prefix_bits = 0
            in_word = True
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            key = transition_key(0, prefix_state, prefix_bits, previous_one, previous_two)
            update_entry(0, key, bit, keys, zero, one, bloom, bloom_mask, stats)
            if history_words >= 1:
                key = transition_key(1, prefix_state, prefix_bits, previous_one, previous_two)
                update_entry(1, key, bit, keys, zero, one, bloom, bloom_mask, stats)
            if history_words >= 2:
                key = transition_key(2, prefix_state, prefix_bits, previous_one, previous_two)
                update_entry(2, key, bit, keys, zero, one, bloom, bloom_mask, stats)
            prefix_state = prefix_step(prefix_state, bit)
            prefix_bits += 1
    return keys, zero, one, bloom, stats


@njit
def layer_probability(
    prior: float,
    lane: int,
    prefix_state: np.uint64,
    prefix_bits: int,
    previous_one: np.uint64,
    previous_two: np.uint64,
    keys: np.ndarray,
    zero: np.ndarray,
    one: np.ndarray,
) -> tuple[float, bool]:
    key = transition_key(lane, prefix_state, prefix_bits, previous_one, previous_two)
    slot, found = locate(keys, key)
    if not found:
        return prior, False
    total = float(zero[slot]) + float(one[slot])
    if total < 1.0:
        return prior, False
    observed = (float(one[slot]) + 0.5) / (total + 1.0)
    reliability = total / (total + PROBABILITY_K)
    return reliability * observed + (1.0 - reliability) * prior, True


@njit
def score_grids(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    hangul: np.ndarray,
    hard_reset: np.ndarray,
    base_keys: np.ndarray,
    base_used: np.ndarray,
    base_long_zero: np.ndarray,
    base_long_one: np.ndarray,
    base_short_zero: np.ndarray,
    base_short_one: np.ndarray,
    base_stats: np.ndarray,
    keys: np.ndarray,
    zero: np.ndarray,
    one: np.ndarray,
) -> tuple:
    base_loss = 0.0
    local_losses = np.zeros(len(ALPHAS), dtype=np.float64)
    one_losses = np.zeros(len(ALPHAS), dtype=np.float64)
    full_losses = np.zeros(len(ALPHAS), dtype=np.float64)
    usage = np.zeros(3, dtype=np.int64)
    rolling = np.uint64(0)
    bits_seen = 0
    previous_one = np.uint64(0)
    previous_two = np.uint64(0)
    history_words = 0
    in_word = False
    prefix_state = PREFIX_SEED
    prefix_bits = 0
    bit_count = 0
    for raw_token in ids:
        token = int(raw_token)
        if hangul[token] == 0 and in_word:
            word = finish_word(prefix_state, prefix_bits)
            previous_two = previous_one
            previous_one = word
            history_words = min(history_words + 1, 2)
            in_word = False
        code = codes[token]
        length = int(lengths[token])
        if hangul[token] != 0 and not in_word:
            prefix_state = PREFIX_SEED
            prefix_bits = 0
            in_word = True
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            base_one = raw.base_probability_one(
                rolling, bits_seen, base_keys, base_used, base_long_zero, base_long_one,
                base_short_zero, base_short_one, base_stats,
            )
            local_one = base_one
            one_word = base_one
            full_one = base_one
            if hangul[token] != 0:
                local_one, used = layer_probability(
                    base_one, 0, prefix_state, prefix_bits, previous_one, previous_two,
                    keys, zero, one,
                )
                usage[0] += int(used)
                one_word = local_one
                if history_words >= 1:
                    one_word, used = layer_probability(
                        one_word, 1, prefix_state, prefix_bits, previous_one, previous_two,
                        keys, zero, one,
                    )
                    usage[1] += int(used)
                full_one = one_word
                if history_words >= 2:
                    full_one, used = layer_probability(
                        full_one, 2, prefix_state, prefix_bits, previous_one, previous_two,
                        keys, zero, one,
                    )
                    usage[2] += int(used)
            base_p = base_one if bit == 1 else 1.0 - base_one
            base_loss -= math.log2(max(base_p, 1e-30))
            for index in range(len(ALPHAS)):
                alpha = ALPHAS[index]
                local_mix = (1.0 - alpha) * base_one + alpha * local_one
                one_mix = (1.0 - alpha) * base_one + alpha * one_word
                full_mix = (1.0 - alpha) * base_one + alpha * full_one
                local_losses[index] -= math.log2(max(local_mix if bit == 1 else 1.0 - local_mix, 1e-30))
                one_losses[index] -= math.log2(max(one_mix if bit == 1 else 1.0 - one_mix, 1e-30))
                full_losses[index] -= math.log2(max(full_mix if bit == 1 else 1.0 - full_mix, 1e-30))
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            bit_count += 1
            if hangul[token] != 0:
                prefix_state = prefix_step(prefix_state, bit)
                prefix_bits += 1
        if hangul[token] == 0 and hard_reset[token] != 0:
            previous_one = np.uint64(0)
            previous_two = np.uint64(0)
            history_words = 0
    return base_loss, local_losses, one_losses, full_losses, usage, bit_count


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    hangul: np.ndarray,
    hard_reset: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[WCBT-{name}] train bit-path word connections", flush=True)
    base_tables = g713.train_tables_variable(train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = base_tables
    transducer_tables = train_transducer(
        train, codes, lengths, hangul, hard_reset, TABLE_BITS, BLOOM_BITS,
    )
    *transducer_arrays, train_stats = transducer_tables
    cal = score_grids(
        calibration, codes, lengths, hangul, hard_reset,
        *base_arrays, base_stats, *transducer_arrays[:3],
    )
    local_i = min(range(len(ALPHAS)), key=lambda i: (cal[1][i], ALPHAS[i]))
    one_i = min(range(len(ALPHAS)), key=lambda i: (cal[2][i], ALPHAS[i]))
    full_i = min(range(len(ALPHAS)), key=lambda i: (cal[3][i], ALPHAS[i]))
    test_score = score_grids(
        test, codes, lengths, hangul, hard_reset,
        *base_arrays, base_stats, *transducer_arrays[:3],
    )
    base_bpc = float(test_score[0] / len(test))
    local_bpc = float(test_score[1][local_i] / len(test))
    one_bpc = float(test_score[2][one_i] / len(test))
    full_bpc = float(test_score[3][full_i] / len(test))
    attempts = np.sum(train_stats[0])
    dropped = np.sum(train_stats[3])
    result = {
        "arm": name,
        "selected_local_alpha": float(ALPHAS[local_i]),
        "selected_one_word_alpha": float(ALPHAS[one_i]),
        "selected_full_alpha": float(ALPHAS[full_i]),
        "base_bpc": base_bpc,
        "local_prefix_bpc": local_bpc,
        "one_word_bpc": one_bpc,
        "full_two_word_bpc": full_bpc,
        "gain_over_base_bpc": base_bpc - full_bpc,
        "word_connection_gain_over_local_bpc": local_bpc - full_bpc,
        "second_word_gain_over_one_word_bpc": one_bpc - full_bpc,
        "calibration_base_bpc": float(cal[0] / len(calibration)),
        "calibration_local_bpc_by_alpha": {
            str(float(alpha)): float(cal[1][i] / len(calibration))
            for i, alpha in enumerate(ALPHAS)
        },
        "calibration_one_word_bpc_by_alpha": {
            str(float(alpha)): float(cal[2][i] / len(calibration))
            for i, alpha in enumerate(ALPHAS)
        },
        "calibration_full_bpc_by_alpha": {
            str(float(alpha)): float(cal[3][i] / len(calibration))
            for i, alpha in enumerate(ALPHAS)
        },
        "test_usage": {
            "local_prefix": int(test_score[4][0]),
            "previous_one_word": int(test_score[4][1]),
            "previous_two_words": int(test_score[4][2]),
            "bits": int(test_score[5]),
        },
        "table": {
            "entries": int(np.count_nonzero(transducer_arrays[0])),
            "capacity": int(len(transducer_arrays[0])),
            "load": float(np.count_nonzero(transducer_arrays[0]) / len(transducer_arrays[0])),
            "attempts": int(attempts),
            "dropped": int(dropped),
            "drop_rate": float(dropped / max(attempts, 1)),
            "stats_by_row_and_lane": train_stats.tolist(),
            "allocated_bytes": int(sum(array.nbytes for array in transducer_arrays)),
        },
        "base_hash": {
            "load": float(base_stats[0] / (1 << TABLE_BITS)),
            "drop_rate": float(
                base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)
            ),
            "allocated_bytes": int(sum(array.nbytes for array in base_arrays)),
        },
        "finite": bool(
            np.isfinite(cal[0]) and np.isfinite(cal[1]).all()
            and np.isfinite(cal[2]).all() and np.isfinite(cal[3]).all()
            and np.isfinite(test_score[0]) and np.isfinite(test_score[1]).all()
            and np.isfinite(test_score[2]).all() and np.isfinite(test_score[3]).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del base_tables, base_arrays, base_stats, transducer_tables, transducer_arrays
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
    train = all_train[:1_000_000]
    calibration = all_val[325_000:337_500]
    test = all_val[337_500:387_500]
    hangul = np.asarray([g712.is_hangul(char) for char in chars], dtype=np.uint8)
    hard_chars = {"\n", "\r", ".", "!", "?", "。", "！", "？"}
    hard_reset = np.asarray([char in hard_chars for char in chars], dtype=np.uint8)
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(train, minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED + 1, False,
    )
    arms: dict[str, Any] = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        arms[name] = run_arm(
            name, train, calibration, test, codes, lengths, hangul, hard_reset,
        )
    true = arms["TRUE"]
    margins = {
        name: arms[name]["full_two_word_bpc"] - true["full_two_word_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    gates = {
        "true_gain_ge_0_20": true["gain_over_base_bpc"] >= 0.20,
        "connection_gain_over_local_ge_0_10": (
            true["word_connection_gain_over_local_bpc"] >= 0.10
        ),
        "second_word_gain_ge_0_01": true["second_word_gain_over_one_word_bpc"] >= 0.01,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "both_context_lanes_used": (
            true["test_usage"]["previous_one_word"] > 0
            and true["test_usage"]["previous_two_words"] > 0
        ),
        "table_drop_lt_0_10": max(row["table"]["drop_rate"] for row in arms.values()) < 0.10,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_WORD_CONNECTION_BIT_TRANSDUCER_TO_REPLICATION"
        if all(gates.values()) else "KILL_WORD_CONNECTION_BIT_TRANSDUCER"
    )
    result = {
        "schema": "GLIM4_01_WORD_CONNECTION_BIT_TRANSDUCER_V1",
        "verdict": verdict,
        "configuration": {
            "train_chars": len(train),
            "calibration_slice": [325_000, 337_500],
            "test_slice": [337_500, 387_500],
            "table_bits": TABLE_BITS,
            "bloom_bits": BLOOM_BITS,
            "probability_k": PROBABILITY_K,
            "alphas": ALPHAS.tolist(),
            "context_word_paths": [0, 1, 2],
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "1M raw-bit audit; no replication/scale/model/4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(CACHE),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[WCBT] gain={true['gain_over_base_bpc']:+.6f} "
        f"connection={true['word_connection_gain_over_local_bpc']:+.6f} "
        f"second={true['second_word_gain_over_one_word_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
