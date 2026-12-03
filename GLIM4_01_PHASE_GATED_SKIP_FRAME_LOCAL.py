#!/usr/bin/env python3
"""GLIM4-01 PGSF: phase-gated skip-frame far bit counts mixed into last-64 bitflow.

Keeps the 4-01 local suffix engine. Does not grow order-64 keys.
Far key = mix(rolling snapshot after char t-LAG, current GLIM field phase).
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
from glim_encoder import CHO_LEN_BITS, JONG_LEN_BITS, JUNG_LEN_BITS


ROOT = Path(__file__).resolve().parent
CACHE_100M = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
CACHE_50M = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_PHASE_GATED_SKIP_FRAME.json"
SCHEMA = "GLIM4_01_PGSF_V1"
SEED = 40_103_801
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
N_PHASE = 8
LAG_DEFAULT = 8
# Locked T64 projected BPC from GLIM4_01_100M_스케일링_판정.md
T64 = {2_000_000: 4.924108, 4_000_000: 4.357859, 10_000_000: 3.991713}


def pick_cache() -> Path:
    if CACHE_100M.exists():
        return CACHE_100M
    return CACHE_50M


@njit
def bit_at(code: np.uint64, length: int, start_index: int) -> int:
    return int((code >> np.uint64(length - 1 - start_index)) & np.uint64(1))


@njit
def field_phase(code: np.uint64, length: int, start_index: int) -> int:
    if length <= 0 or start_index < 0:
        return 0
    if bit_at(code, length, 0) == 0:
        return 0
    if start_index == 0:
        return 0
    pos = 1
    if start_index < pos + CHO_LEN_BITS:
        return 1
    cho_len = 0
    for offset in range(CHO_LEN_BITS):
        cho_len = (cho_len << 1) | bit_at(code, length, pos + offset)
    pos += CHO_LEN_BITS
    if start_index < pos + cho_len:
        return 2
    pos += cho_len
    if start_index < pos + JUNG_LEN_BITS:
        return 3
    jung_len = 0
    for offset in range(JUNG_LEN_BITS):
        jung_len = (jung_len << 1) | bit_at(code, length, pos + offset)
    pos += JUNG_LEN_BITS
    if start_index < pos + jung_len:
        return 4
    pos += jung_len
    if start_index < pos + JONG_LEN_BITS:
        return 5
    jong_len = 0
    for offset in range(JONG_LEN_BITS):
        jong_len = (jong_len << 1) | bit_at(code, length, pos + offset)
    pos += JONG_LEN_BITS
    if start_index < pos + jong_len:
        return 6
    return 7


@njit
def far_index(snapshot: np.uint64, phase: int, mask: int) -> int:
    mixed = (snapshot * GOLDEN) ^ (np.uint64(phase + 1) * GOLDEN)
    mixed ^= mixed >> np.uint64(33)
    return int(mixed) & mask


@njit
def local_p_one(
    rolling: np.uint64,
    bits_seen: int,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    global_p: float,
) -> tuple:
    mask = len(keys) - 1
    if bits_seen >= g712.LONG_ORDER:
        slot, found = g712.locate_slot(keys, used, rolling, mask)
        if found:
            zero = float(long_zero[slot])
            one = float(long_one[slot])
            total = zero + one
            if total >= 2.0:
                return (one + 0.5) / (total + 1.0), total, 2
    if bits_seen >= g712.SHORT_ORDER:
        short = int(rolling & np.uint64(len(short_zero) - 1))
        zero = float(short_zero[short])
        one = float(short_one[short])
        total = zero + one
        if total >= 1.0:
            return (one + 0.5) / (total + 1.0), total, 1
    return global_p, 0.0, 0


@njit
def train_far(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    lag: int,
    far_bits: int,
) -> tuple:
    size = 1 << far_bits
    zero = np.zeros(size, dtype=np.uint32)
    one = np.zeros(size, dtype=np.uint32)
    snaps = np.zeros(len(ids), dtype=np.uint64)
    rolling = np.uint64(0)
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            if char_index >= lag:
                phase = field_phase(code, length, start_index)
                index = far_index(snaps[char_index - lag], phase, size - 1)
                if bit == 0:
                    zero[index] += 1
                else:
                    one[index] += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
        snaps[char_index] = rolling
    return zero, one, snaps


@njit
def score_mix(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    train_stats: np.ndarray,
    far_zero: np.ndarray,
    far_one: np.ndarray,
    lag: int,
    use_far: int,
) -> np.ndarray:
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    global_p = (global_one + 0.5) / (global_zero + global_one + 1.0)
    far_mask = len(far_zero) - 1
    snaps = np.zeros(len(ids), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    loss_local = 0.0
    loss_mix = 0.0
    scored = 0
    far_hits = 0
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            p_local, local_mass, _kind = local_p_one(
                rolling, bits_seen, keys, used, long_zero, long_one,
                short_zero, short_one, global_p,
            )
            p_mix = p_local
            if use_far == 1 and char_index >= lag:
                phase = field_phase(code, length, start_index)
                index = far_index(snaps[char_index - lag], phase, far_mask)
                fz = float(far_zero[index])
                fo = float(far_one[index])
                far_mass = fz + fo
                if far_mass >= 2.0:
                    p_far = (fo + 0.5) / (far_mass + 1.0)
                    denom = local_mass + far_mass
                    if denom > 0.0:
                        p_mix = (local_mass * p_local + far_mass * p_far) / denom
                    else:
                        p_mix = 0.5 * p_local + 0.5 * p_far
                    far_hits += 1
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
    n_chars = float(len(ids))
    return np.asarray(
        [
            loss_local,
            loss_mix,
            float(scored),
            n_chars,
            float(far_hits),
        ],
        dtype=np.float64,
    )


def run_arm(
    name: str,
    train: np.ndarray,
    val: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    local_bits: int,
    far_bits: int,
    lag: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[{name}] train local {local_bits}b + far {far_bits}b lag={lag}", flush=True)
    keys, used, long_zero, long_one, short_zero, short_one, stats = g713.train_tables_variable(
        train, codes, lengths, local_bits,
    )
    far_zero, far_one, _snaps = train_far(train, codes, lengths, lag, far_bits)
    local_row = score_mix(
        val, codes, lengths, keys, used, long_zero, long_one, short_zero, short_one,
        stats, far_zero, far_one, lag, 0,
    )
    mix_row = score_mix(
        val, codes, lengths, keys, used, long_zero, long_one, short_zero, short_one,
        stats, far_zero, far_one, lag, 1,
    )
    n_chars = float(mix_row[3])
    result = {
        "arm": name,
        "local_char_bpc": float(local_row[0] / n_chars),
        "mix_char_bpc": float(mix_row[1] / n_chars),
        "far_gain_bpc": float((local_row[0] - mix_row[1]) / n_chars),
        "local_bit_bpc": float(local_row[0] / local_row[2]),
        "mix_bit_bpc": float(mix_row[1] / mix_row[2]),
        "far_hit_rate": float(mix_row[4] / mix_row[2]),
        "far_nonzero": int(np.count_nonzero(far_zero) + np.count_nonzero(far_one)),
        "far_bytes": int(far_zero.nbytes + far_one.nbytes),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_char_bpc']:.4f} "
        f"mix={result['mix_char_bpc']:.4f} dFar={result['far_gain_bpc']:+.4f}",
        flush=True,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--val-chars", type=int, default=8_000)
    parser.add_argument("--local-bits", type=int, default=22)
    parser.add_argument("--far-bits", type=int, default=16)
    parser.add_argument("--lag", type=int, default=LAG_DEFAULT)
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
    true_codes, true_lengths, _true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    arms = {
        "TRUE": run_arm(
            "TRUE", train, val, true_codes, true_lengths,
            args.local_bits, args.far_bits, args.lag,
        ),
        "SHUFFLE": run_arm(
            "SHUFFLE", train, val, shuffle_codes, shuffle_lengths,
            args.local_bits, args.far_bits, args.lag,
        ),
        "TOKEN": run_arm(
            "TOKEN", train, val, token_codes, token_lengths,
            args.local_bits, args.far_bits, args.lag,
        ),
    }
    true = arms["TRUE"]
    gates = {
        "far_helps_true": true["far_gain_bpc"] >= 0.02,
        "mix_beats_shuffle": true["mix_char_bpc"] < arms["SHUFFLE"]["mix_char_bpc"],
        "mix_beats_token": true["mix_char_bpc"] < arms["TOKEN"]["mix_char_bpc"],
        "far_table_under_64mb": true["far_bytes"] < 64 * 1024 * 1024,
    }
    passed = all(gates.values())
    t64 = T64.get(args.train_chars)
    verdict = "PASS_PGSF_SMOKE_GATES" if passed else "HOLD_PGSF_NO_FAR_HELP"
    if passed and t64 is not None and true["mix_char_bpc"] >= t64:
        verdict = "HOLD_PGSF_GATES_BUT_NOT_T64"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "goal": "beat T64 BPC and slope at 10/50/100M on the locked 4-01 sheet",
        "hypothesis": "phase_gated_skip_frame_lag8",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "local_bits": args.local_bits,
            "far_bits": args.far_bits,
            "lag": args.lag,
        },
        "t64_reference_projected_bpc": t64,
        "note": "this run scores raw executable-bit NLL / char, not 1024-position grammar projection",
        "arms": arms,
        "gates": gates,
        "passed_smoke_gates": passed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
