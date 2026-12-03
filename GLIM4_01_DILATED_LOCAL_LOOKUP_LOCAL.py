#!/usr/bin/env python3
"""GLIM4-01 dilated local lookup: reread the same 4-01 last-64 table at a skip snapshot.

No extra far table. At each bit, if both current rolling and the snapshot after
char t-LAG hit the local long table, mix by count. Neural dilated residual already
chose weight 0 at 10M; this is the integer same-table skip check.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import bit_at, local_p_one, pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_DILATED_LOCAL_LOOKUP.json"
SCHEMA = "GLIM4_01_DLL_V1"
SEED = 40_103_911
LAG = 8


@njit
def lookup_long(rolling, keys, used, long_zero, long_one):
    mask = len(keys) - 1
    slot, found = g712.locate_slot(keys, used, rolling, mask)
    if not found:
        return 0.5, 0.0, 0
    zero = float(long_zero[slot])
    one = float(long_one[slot])
    total = zero + one
    if total < 2.0:
        return 0.5, 0.0, 0
    return (one + 0.5) / (total + 1.0), total, 1


@njit
def score_dilated(
    ids, codes, lengths, keys, used, long_zero, long_one,
    short_zero, short_one, train_stats, lag, use_skip,
):
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    global_p = (global_one + 0.5) / (global_zero + global_one + 1.0)
    snaps = np.zeros(len(ids), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    loss_local = 0.0
    loss_mix = 0.0
    scored = 0
    both = 0
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            p_local, mass, _kind = local_p_one(
                rolling, bits_seen, keys, used, long_zero, long_one,
                short_zero, short_one, global_p,
            )
            p_mix = p_local
            if use_skip == 1 and char_index >= lag:
                p_skip, skip_mass, hit = lookup_long(
                    snaps[char_index - lag], keys, used, long_zero, long_one,
                )
                if hit == 1 and mass >= 2.0 and skip_mass >= 2.0:
                    p_mix = (mass * p_local + skip_mass * p_skip) / (mass + skip_mass)
                    both += 1
            if p_local < g712.PROBABILITY_FLOOR:
                p_local = g712.PROBABILITY_FLOOR
            elif p_local > 1.0 - g712.PROBABILITY_FLOOR:
                p_local = 1.0 - g712.PROBABILITY_FLOOR
            if p_mix < g712.PROBABILITY_FLOOR:
                p_mix = g712.PROBABILITY_FLOOR
            elif p_mix > 1.0 - g712.PROBABILITY_FLOOR:
                p_mix = 1.0 - g712.PROBABILITY_FLOOR
            chosen_local = p_local if bit == 1 else 1.0 - p_local
            chosen_mix = p_mix if bit == 1 else 1.0 - p_mix
            loss_local -= math.log2(chosen_local)
            loss_mix -= math.log2(chosen_mix)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            scored += 1
        snaps[char_index] = rolling
    return np.asarray(
        [loss_local, loss_mix, float(scored), float(len(ids)), float(both)],
        dtype=np.float64,
    )


def run_arm(name, train, val, codes, lengths, local_bits):
    started = time.perf_counter()
    print(f"[{name}] dilated local lookup lag={LAG}", flush=True)
    keys, used, long_zero, long_one, short_zero, short_one, stats = g713.train_tables_variable(
        train, codes, lengths, local_bits,
    )
    local_row = score_dilated(
        val, codes, lengths, keys, used, long_zero, long_one,
        short_zero, short_one, stats, LAG, 0,
    )
    mix_row = score_dilated(
        val, codes, lengths, keys, used, long_zero, long_one,
        short_zero, short_one, stats, LAG, 1,
    )
    n_chars = float(mix_row[3])
    result = {
        "arm": name,
        "local_char_bpc": float(local_row[0] / n_chars),
        "mix_char_bpc": float(mix_row[1] / n_chars),
        "far_gain_bpc": float((local_row[0] - mix_row[1]) / n_chars),
        "both_hit_rate": float(mix_row[4] / mix_row[2]),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_char_bpc']:.4f} "
        f"mix={result['mix_char_bpc']:.4f} dFar={result['far_gain_bpc']:+.4f} "
        f"both={result['both_hit_rate']:.3f}",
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
        "far_helps_true": true["far_gain_bpc"] >= 0.02,
        "mix_beats_shuffle": true["mix_char_bpc"] < arms["SHUFFLE"]["mix_char_bpc"],
        "mix_beats_token": true["mix_char_bpc"] < arms["TOKEN"]["mix_char_bpc"],
        "does_not_hurt_local": true["far_gain_bpc"] >= -0.005,
    }
    passed = all(gates.values())
    verdict = "PASS_DLL_SMOKE_GATES" if passed else "HOLD_DLL_NO_FAR_HELP"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "dilated_local_lookup_lag8",
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "arms": arms,
        "gates": gates,
        "passed_smoke_gates": passed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
