#!/usr/bin/env python3
"""Discrete predictive-state quotient automaton over executable GLIM word paths."""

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
import GLIM4_01_WORD_CONNECTION_BIT_TRANSDUCER_AUDIT as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = parent.CACHE
PARENT = ROOT / "GLIM4_01_WORD_CONNECTION_BIT_TRANSDUCER_1M.json"
DESIGN = ROOT / "GLIM4_01_PREDICTIVE_QUOTIENT_BIT_AUTOMATON_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_PREDICTIVE_QUOTIENT_BIT_AUTOMATON_1M.json"
STATE_MAP_BITS = 20
STATE_DEPTH = 3
MINIMUM_OUTGOING = 4
TABLE_BITS = 23
BLOOM_BITS = 27
ALPHAS = parent.ALPHAS


@njit
def state_locate(keys: np.ndarray, key: np.uint64) -> tuple[int, bool]:
    mask = np.int64(len(keys) - 1)
    slot = np.int64(g712.mix64(key) & np.uint64(mask))
    for _ in range(32):
        current = keys[slot]
        if current == 0:
            return slot, False
        if current == key:
            return slot, True
        slot = (slot + np.int64(1)) & mask
    return -1, False


@njit
def extract_word_records(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    hangul: np.ndarray,
    hard_reset: np.ndarray,
) -> tuple:
    hashes = np.empty(len(ids) + 1, dtype=np.uint64)
    prefixes = np.zeros(len(ids) + 1, dtype=np.uint8)
    prefix_lengths = np.zeros(len(ids) + 1, dtype=np.uint8)
    segments = np.zeros(len(ids) + 1, dtype=np.int32)
    count = 0
    segment = 0
    in_word = False
    state = parent.PREFIX_SEED
    bits = 0
    first = np.uint8(0)
    first_length = 0
    for raw_token in ids:
        token = int(raw_token)
        if hangul[token] == 0:
            if in_word:
                hashes[count] = parent.finish_word(state, bits)
                prefixes[count] = first
                prefix_lengths[count] = np.uint8(first_length)
                segments[count] = segment
                count += 1
                in_word = False
            if hard_reset[token] != 0:
                segment += 1
            continue
        if not in_word:
            state = parent.PREFIX_SEED
            bits = 0
            first = np.uint8(0)
            first_length = 0
            in_word = True
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if first_length < STATE_DEPTH:
                first = np.uint8((int(first) << 1) | bit)
                first_length += 1
            state = parent.prefix_step(state, bit)
            bits += 1
    if in_word:
        hashes[count] = parent.finish_word(state, bits)
        prefixes[count] = first
        prefix_lengths[count] = np.uint8(first_length)
        segments[count] = segment
        count += 1
    return hashes[:count], prefixes[:count], prefix_lengths[:count], segments[:count]


@njit
def build_state_map(
    word_hashes: np.ndarray,
    prefixes: np.ndarray,
    prefix_lengths: np.ndarray,
    segments: np.ndarray,
    map_bits: int,
) -> tuple:
    capacity = 1 << map_bits
    keys = np.zeros(capacity, dtype=np.uint64)
    states = np.zeros(capacity, dtype=np.uint16)
    zero = np.zeros((capacity, 7), dtype=np.uint32)
    one = np.zeros((capacity, 7), dtype=np.uint32)
    frequency = np.zeros(capacity, dtype=np.uint32)
    stats = np.zeros(6, dtype=np.int64)
    for word in word_hashes:
        slot, found = state_locate(keys, word)
        if slot < 0:
            stats[2] += 1
            continue
        if not found:
            keys[slot] = word
            stats[0] += 1
        else:
            stats[1] += 1
        if frequency[slot] < np.uint32(0xFFFFFFFF):
            frequency[slot] += np.uint32(1)
    for index in range(1, len(word_hashes)):
        if segments[index - 1] != segments[index]:
            continue
        slot, found = state_locate(keys, word_hashes[index - 1])
        if not found:
            continue
        node = 0
        length = min(int(prefix_lengths[index]), STATE_DEPTH)
        code = int(prefixes[index])
        for depth in range(length):
            bit = (code >> (length - depth - 1)) & 1
            if bit == 0:
                if zero[slot, node] < np.uint32(0xFFFFFFFF):
                    zero[slot, node] += np.uint32(1)
            else:
                if one[slot, node] < np.uint32(0xFFFFFFFF):
                    one[slot, node] += np.uint32(1)
            node = node * 2 + 1 + bit
        stats[3] += 1
    class_seen = np.zeros(2188, dtype=np.uint8)
    for slot in range(capacity):
        if keys[slot] == 0:
            continue
        root_total = int(zero[slot, 0]) + int(one[slot, 0])
        if root_total < MINIMUM_OUTGOING:
            stats[4] += 1
            continue
        code = 0
        multiplier = 1
        for node in range(7):
            total = int(zero[slot, node]) + int(one[slot, node])
            bucket = 1
            if total >= MINIMUM_OUTGOING:
                scaled_one = 5 * int(one[slot, node])
                if scaled_one < 2 * total:
                    bucket = 0
                elif scaled_one > 3 * total:
                    bucket = 2
            code += bucket * multiplier
            multiplier *= 3
        states[slot] = np.uint16(code + 1)
        class_seen[code + 1] = np.uint8(1)
        stats[5] += 1
    return keys, states, frequency, zero, one, class_seen, stats


@njit
def lookup_state(word: np.uint64, keys: np.ndarray, states: np.ndarray) -> int:
    slot, found = state_locate(keys, word)
    if not found:
        return 0
    return int(states[slot])


@njit
def train_quotient_transducer(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    hangul: np.ndarray,
    hard_reset: np.ndarray,
    state_keys: np.ndarray,
    state_values: np.ndarray,
    table_bits: int,
    bloom_bits: int,
) -> tuple:
    keys = np.zeros(1 << table_bits, dtype=np.uint64)
    zero = np.zeros(1 << table_bits, dtype=np.uint32)
    one = np.zeros(1 << table_bits, dtype=np.uint32)
    bloom = np.zeros(1 << (bloom_bits - 6), dtype=np.uint64)
    stats = np.zeros((5, 3), dtype=np.int64)
    bloom_mask = (1 << bloom_bits) - 1
    previous_one = 0
    previous_two = 0
    history = 0
    in_word = False
    prefix_state = parent.PREFIX_SEED
    prefix_bits = 0
    for raw_token in ids:
        token = int(raw_token)
        if hangul[token] == 0:
            if in_word:
                word = parent.finish_word(prefix_state, prefix_bits)
                previous_two = previous_one
                previous_one = lookup_state(word, state_keys, state_values)
                history = min(history + 1, 2)
                in_word = False
            if hard_reset[token] != 0:
                previous_one = 0
                previous_two = 0
                history = 0
            continue
        if not in_word:
            prefix_state = parent.PREFIX_SEED
            prefix_bits = 0
            in_word = True
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            key = parent.transition_key(
                0, prefix_state, prefix_bits, np.uint64(0), np.uint64(0),
            )
            parent.update_entry(0, key, bit, keys, zero, one, bloom, bloom_mask, stats)
            if history >= 1 and previous_one > 0:
                key = parent.transition_key(
                    1, prefix_state, prefix_bits,
                    np.uint64(previous_one), np.uint64(0),
                )
                parent.update_entry(1, key, bit, keys, zero, one, bloom, bloom_mask, stats)
            if history >= 2 and previous_one > 0 and previous_two > 0:
                key = parent.transition_key(
                    2, prefix_state, prefix_bits,
                    np.uint64(previous_one), np.uint64(previous_two),
                )
                parent.update_entry(2, key, bit, keys, zero, one, bloom, bloom_mask, stats)
            prefix_state = parent.prefix_step(prefix_state, bit)
            prefix_bits += 1
    return keys, zero, one, bloom, stats


@njit
def score_grids(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    hangul: np.ndarray,
    hard_reset: np.ndarray,
    state_keys: np.ndarray,
    state_values: np.ndarray,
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
    state_audit = np.zeros(3, dtype=np.int64)
    rolling = np.uint64(0)
    bits_seen = 0
    previous_one = 0
    previous_two = 0
    history = 0
    in_word = False
    prefix_state = parent.PREFIX_SEED
    prefix_bits = 0
    bit_count = 0
    for raw_token in ids:
        token = int(raw_token)
        if hangul[token] == 0 and in_word:
            word = parent.finish_word(prefix_state, prefix_bits)
            previous_two = previous_one
            previous_one = lookup_state(word, state_keys, state_values)
            history = min(history + 1, 2)
            state_audit[0] += 1
            state_audit[1] += int(previous_one > 0)
            in_word = False
        code = codes[token]
        length = int(lengths[token])
        if hangul[token] != 0 and not in_word:
            prefix_state = parent.PREFIX_SEED
            prefix_bits = 0
            in_word = True
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            base_one = parent.raw.base_probability_one(
                rolling, bits_seen, base_keys, base_used, base_long_zero, base_long_one,
                base_short_zero, base_short_one, base_stats,
            )
            local_one = base_one
            one_word = base_one
            full_one = base_one
            if hangul[token] != 0:
                local_one, used = parent.layer_probability(
                    base_one, 0, prefix_state, prefix_bits,
                    np.uint64(0), np.uint64(0), keys, zero, one,
                )
                usage[0] += int(used)
                one_word = local_one
                if history >= 1 and previous_one > 0:
                    one_word, used = parent.layer_probability(
                        one_word, 1, prefix_state, prefix_bits,
                        np.uint64(previous_one), np.uint64(0), keys, zero, one,
                    )
                    usage[1] += int(used)
                full_one = one_word
                if history >= 2 and previous_one > 0 and previous_two > 0:
                    full_one, used = parent.layer_probability(
                        full_one, 2, prefix_state, prefix_bits,
                        np.uint64(previous_one), np.uint64(previous_two), keys, zero, one,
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
                prefix_state = parent.prefix_step(prefix_state, bit)
                prefix_bits += 1
        if hangul[token] == 0 and hard_reset[token] != 0:
            previous_one = 0
            previous_two = 0
            history = 0
            state_audit[2] += 1
    return base_loss, local_losses, one_losses, full_losses, usage, bit_count, state_audit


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
    print(f"[PQBA-{name}] induce predictive quotient states", flush=True)
    records = extract_word_records(train, codes, lengths, hangul, hard_reset)
    state_tables = build_state_map(*records, STATE_MAP_BITS)
    state_keys, state_values, state_frequency, state_zero, state_one, classes, state_stats = state_tables
    base_tables = g713.train_tables_variable(train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = base_tables
    transducer_tables = train_quotient_transducer(
        train, codes, lengths, hangul, hard_reset, state_keys, state_values,
        TABLE_BITS, BLOOM_BITS,
    )
    *transducer_arrays, train_stats = transducer_tables
    cal = score_grids(
        calibration, codes, lengths, hangul, hard_reset, state_keys, state_values,
        *base_arrays, base_stats, *transducer_arrays[:3],
    )
    local_i = min(range(len(ALPHAS)), key=lambda i: (cal[1][i], ALPHAS[i]))
    one_i = min(range(len(ALPHAS)), key=lambda i: (cal[2][i], ALPHAS[i]))
    full_i = min(range(len(ALPHAS)), key=lambda i: (cal[3][i], ALPHAS[i]))
    test_score = score_grids(
        test, codes, lengths, hangul, hard_reset, state_keys, state_values,
        *base_arrays, base_stats, *transducer_arrays[:3],
    )
    base_bpc = float(test_score[0] / len(test))
    local_bpc = float(test_score[1][local_i] / len(test))
    one_bpc = float(test_score[2][one_i] / len(test))
    full_bpc = float(test_score[3][full_i] / len(test))
    attempts = int(np.sum(train_stats[0]))
    dropped = int(np.sum(train_stats[3]))
    result = {
        "arm": name,
        "selected_local_alpha": float(ALPHAS[local_i]),
        "selected_one_state_alpha": float(ALPHAS[one_i]),
        "selected_full_alpha": float(ALPHAS[full_i]),
        "base_bpc": base_bpc,
        "local_prefix_bpc": local_bpc,
        "one_state_bpc": one_bpc,
        "full_two_state_bpc": full_bpc,
        "gain_over_base_bpc": base_bpc - full_bpc,
        "quotient_connection_gain_over_local_bpc": local_bpc - full_bpc,
        "second_state_gain_over_one_state_bpc": one_bpc - full_bpc,
        "state": {
            "word_records": int(len(records[0])),
            "word_types": int(state_stats[0]),
            "qualified_word_types": int(state_stats[5]),
            "active_classes": int(np.count_nonzero(classes)),
            "map_capacity": int(len(state_keys)),
            "map_load": float(state_stats[0] / len(state_keys)),
            "map_dropped": int(state_stats[2]),
            "test_completed_words": int(test_score[6][0]),
            "test_state_hits": int(test_score[6][1]),
            "test_state_coverage": float(test_score[6][1] / max(test_score[6][0], 1)),
        },
        "test_usage": {
            "local_prefix": int(test_score[4][0]),
            "previous_one_state": int(test_score[4][1]),
            "previous_two_states": int(test_score[4][2]),
            "bits": int(test_score[5]),
        },
        "table": {
            "entries": int(np.count_nonzero(transducer_arrays[0])),
            "capacity": int(len(transducer_arrays[0])),
            "load": float(np.count_nonzero(transducer_arrays[0]) / len(transducer_arrays[0])),
            "drop_rate": float(dropped / max(attempts, 1)),
            "allocated_bytes": int(sum(array.nbytes for array in transducer_arrays)),
        },
        "finite": bool(
            np.isfinite(cal[0]) and np.isfinite(cal[1]).all()
            and np.isfinite(cal[2]).all() and np.isfinite(cal[3]).all()
            and np.isfinite(test_score[0]) and np.isfinite(test_score[1]).all()
            and np.isfinite(test_score[2]).all() and np.isfinite(test_score[3]).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del records, state_tables, state_keys, state_values, state_frequency
    del state_zero, state_one, classes, state_stats, base_tables, base_arrays, base_stats
    del transducer_tables, transducer_arrays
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
    calibration = all_val[387_500:400_000]
    test = all_val[400_000:450_000]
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
        name: arms[name]["full_two_state_bpc"] - true["full_two_state_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    gates = {
        "true_gain_ge_0_20": true["gain_over_base_bpc"] >= 0.20,
        "quotient_gain_over_local_ge_0_10": (
            true["quotient_connection_gain_over_local_bpc"] >= 0.10
        ),
        "second_state_gain_ge_0_01": true["second_state_gain_over_one_state_bpc"] >= 0.01,
        "state_coverage_ge_0_70": true["state"]["test_state_coverage"] >= 0.70,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "table_drop_lt_0_10": max(row["table"]["drop_rate"] for row in arms.values()) < 0.10,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_PREDICTIVE_QUOTIENT_BIT_AUTOMATON_TO_REPLICATION"
        if all(gates.values()) else "KILL_PREDICTIVE_QUOTIENT_BIT_AUTOMATON"
    )
    result = {
        "schema": "GLIM4_01_PREDICTIVE_QUOTIENT_BIT_AUTOMATON_V1",
        "verdict": verdict,
        "configuration": {
            "train_chars": len(train),
            "calibration_slice": [387_500, 400_000],
            "test_slice": [400_000, 450_000],
            "state_map_bits": STATE_MAP_BITS,
            "state_depth": STATE_DEPTH,
            "maximum_states": 3 ** 7,
            "minimum_outgoing": MINIMUM_OUTGOING,
            "successor_table_bits": TABLE_BITS,
            "bloom_bits": BLOOM_BITS,
            "alphas": ALPHAS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "1M quotient-automaton audit; no replication/scale/model/4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_result_sha256": provenance.sha256_file(PARENT),
            "parent_source_sha256": provenance.sha256_file(Path(parent.__file__)),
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
        f"[PQBA] gain={true['gain_over_base_bpc']:+.6f} "
        f"quotient={true['quotient_connection_gain_over_local_bpc']:+.6f} "
        f"second={true['second_state_gain_over_one_state_bpc']:+.6f} "
        f"coverage={true['state']['test_state_coverage']:.3f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
