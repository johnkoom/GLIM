#!/usr/bin/env python3
"""GLIM4-01 SCS: 4-01-width suffix of GLIM content bits only.

Length-prefix field bits (cho/jung/jong length) stay in the prediction
target but do not enter the rolling key. The register therefore covers more
characters at the same 64-bit width. Phase is XOR-mixed so length-bit and
content-bit targets do not share a Bernoulli. No second next-bit table, no
order-128 growth, no 초중종 identity table.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import bit_at, field_phase, pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_SCS_SMOKE_400K.json"
SCHEMA = "GLIM4_01_SCS_V1"
SEED = 40_104_501
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
CONTENT_ORDER = 64
T64_RAW_HINT = {400_000: 6.099937, 2_000_000: 4.924108, 4_000_000: 4.357859}


@njit
def is_length_phase(phase: int) -> int:
    return 1 if phase == 1 or phase == 3 or phase == 5 else 0


@njit
def scs_key(content_roll: np.uint64, phase: int) -> np.uint64:
    return content_roll ^ (np.uint64(phase + 1) * GOLDEN)


@njit
def train_scs(ids, codes, lengths, table_bits):
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    long_zero = np.zeros(size, dtype=np.uint32)
    long_one = np.zeros(size, dtype=np.uint32)
    short_size = 1 << g712.SHORT_ORDER
    short_zero = np.zeros(short_size, dtype=np.uint32)
    short_one = np.zeros(short_size, dtype=np.uint32)
    content_roll = np.uint64(0)
    content_seen = 0
    inserted = 0
    dropped = 0
    global_zero = 0
    global_one = 0
    short_mask = short_size - 1
    bits_seen = 0
    skipped_length = 0
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            phase = field_phase(code, length, start_index)
            key = scs_key(content_roll, phase)
            if content_seen >= CONTENT_ORDER:
                slot, found = g712.locate_slot(keys, used, key, mask)
                if slot >= 0:
                    if not found:
                        used[slot] = 1
                        keys[slot] = key
                        inserted += 1
                    if bit == 0:
                        long_zero[slot] += 1
                    else:
                        long_one[slot] += 1
                else:
                    dropped += 1
            if content_seen >= 1:
                short = int(key & np.uint64(short_mask))
                if bit == 0:
                    short_zero[short] += 1
                else:
                    short_one[short] += 1
            if bit == 0:
                global_zero += 1
            else:
                global_one += 1
            if is_length_phase(phase) == 0:
                content_roll = (content_roll << np.uint64(1)) | np.uint64(bit)
                content_seen += 1
            else:
                skipped_length += 1
            bits_seen += 1
    stats = np.asarray(
        [inserted, dropped, global_zero, global_one, bits_seen, content_seen, skipped_length],
        dtype=np.int64,
    )
    return keys, used, long_zero, long_one, short_zero, short_one, stats


@njit
def score_scs(ids, codes, lengths, keys, used, long_zero, long_one, short_zero, short_one, stats):
    mask = len(keys) - 1
    short_mask = len(short_zero) - 1
    global_p = (float(stats[3]) + 0.5) / (float(stats[2] + stats[3]) + 1.0)
    content_roll = np.uint64(0)
    content_seen = 0
    loss = 0.0
    scored = 0
    long_hits = 0
    short_hits = 0
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            phase = field_phase(code, length, start_index)
            key = scs_key(content_roll, phase)
            p_one = global_p
            used_model = 0
            if content_seen >= CONTENT_ORDER:
                slot, found = g712.locate_slot(keys, used, key, mask)
                if found:
                    zero = float(long_zero[slot])
                    one = float(long_one[slot])
                    total = zero + one
                    if total >= 2.0:
                        p_one = (one + 0.5) / (total + 1.0)
                        used_model = 2
            if used_model == 0 and content_seen >= 1:
                short = int(key & np.uint64(short_mask))
                zero = float(short_zero[short])
                one = float(short_one[short])
                total = zero + one
                if total >= 1.0:
                    p_one = (one + 0.5) / (total + 1.0)
                    used_model = 1
            if p_one < g712.PROBABILITY_FLOOR:
                p_one = g712.PROBABILITY_FLOOR
            elif p_one > 1.0 - g712.PROBABILITY_FLOOR:
                p_one = 1.0 - g712.PROBABILITY_FLOOR
            chosen = p_one if bit == 1 else 1.0 - p_one
            loss -= math.log2(chosen)
            scored += 1
            if used_model == 2:
                long_hits += 1
            elif used_model == 1:
                short_hits += 1
            if is_length_phase(phase) == 0:
                content_roll = (content_roll << np.uint64(1)) | np.uint64(bit)
                content_seen += 1
    return np.asarray(
        [loss, float(scored), float(len(ids)), float(long_hits), float(short_hits)],
        dtype=np.float64,
    )


def run_arm(name, train, val, codes, lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] SCS content-suffix vs vanilla order64", flush=True)
    v_keys, v_used, v_lz, v_lo, v_sz, v_so, v_stats = g713.train_tables_variable(
        train, codes, lengths, table_bits,
    )
    vanilla = g713.score_tables_variable(
        val, codes, lengths, v_keys, v_used, v_lz, v_lo, v_sz, v_so, v_stats,
    )
    c_keys, c_used, c_lz, c_lo, c_sz, c_so, c_stats = train_scs(
        train, codes, lengths, table_bits,
    )
    scs = score_scs(val, codes, lengths, c_keys, c_used, c_lz, c_lo, c_sz, c_so, c_stats)
    n_chars = float(len(val))
    result = {
        "arm": name,
        "vanilla_char_bpc": float(vanilla[0] / n_chars),
        "vanilla_long_hit_rate": float(vanilla[2] / vanilla[1]),
        "scs_char_bpc": float(scs[0] / n_chars),
        "scs_minus_vanilla_bpc": float((scs[0] - vanilla[0]) / n_chars),
        "scs_long_hit_rate": float(scs[3] / scs[1]),
        "scs_short_hit_rate": float(scs[4] / scs[1]),
        "scs_dropped": int(c_stats[1]),
        "scs_inserted": int(c_stats[0]),
        "content_bits_trained": int(c_stats[5]),
        "length_bits_skipped_from_key": int(c_stats[6]),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} vanilla={result['vanilla_char_bpc']:.4f} "
        f"scs={result['scs_char_bpc']:.4f} d={result['scs_minus_vanilla_bpc']:+.4f} "
        f"long={result['scs_long_hit_rate']:.3f} short={result['scs_short_hit_rate']:.3f}",
        flush=True,
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--val-chars", type=int, default=8_000)
    parser.add_argument("--local-bits", type=int, default=22)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    arms = {
        "TRUE": run_arm("TRUE", train, val, true_codes, true_lengths, args.local_bits),
        "SHUFFLE": run_arm("SHUFFLE", train, val, shuffle_codes, shuffle_lengths, args.local_bits),
        "TOKEN": run_arm("TOKEN", train, val, token_codes, token_lengths, args.local_bits),
    }
    true = arms["TRUE"]
    gates = {
        "scs_beats_shuffle": true["scs_char_bpc"] < arms["SHUFFLE"]["scs_char_bpc"],
        "scs_beats_token": true["scs_char_bpc"] < arms["TOKEN"]["scs_char_bpc"],
        "not_exploded": true["scs_char_bpc"] < true["vanilla_char_bpc"] + 2.5,
        "beats_vanilla": true["scs_char_bpc"] < true["vanilla_char_bpc"] - 0.02,
    }
    if gates["beats_vanilla"] and gates["scs_beats_shuffle"] and gates["scs_beats_token"]:
        verdict = "PASS_SCS_BEATS_VANILLA_SMOKE"
    elif gates["scs_beats_shuffle"] and gates["scs_beats_token"] and gates["not_exploded"]:
        verdict = "HOLD_SCS_OWNERSHIP_NO_VANILLA_WIN"
    else:
        verdict = "HOLD_SCS_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "structural_content_suffix_skip_length_fields",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "local_bits": args.local_bits,
            "content_order": CONTENT_ORDER,
        },
        "t64_projected_hint": T64_RAW_HINT.get(args.train_chars),
        "arms": arms,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
