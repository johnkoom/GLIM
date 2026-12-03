#!/usr/bin/env python3
"""GLIM4-01: raw executable tape plus persistent cho/jung/jong bit tapes."""

from __future__ import annotations

import argparse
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


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_PARALLEL_ROLE_TAPES_1M.json"
SCHEMA = "GLIM4_01_PARALLEL_ROLE_TAPES_V1"
SEED = 40_101_601
MAX_BITS = 64
TAG_UNUSED = 255
ROLE_ORDER = 64
ROLE_BETA = 8.0
ALPHA_GRID = np.asarray([0.0, 0.25, 0.5, 1.0], dtype=np.float64)


def codeword_tags(codes: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Mark each executable bit as grammar/special, cho, jung or jong."""
    tags = np.full((len(codes), MAX_BITS), TAG_UNUSED, dtype=np.uint8)
    role_counts = np.zeros(4, dtype=np.int64)
    maximum_position = np.zeros(4, dtype=np.int64)
    failures = 0
    for token, (raw_code, raw_length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        length = int(raw_length)
        bits = format(int(raw_code), f"0{length}b")
        local = np.zeros(length, dtype=np.uint8)
        if bits[0] == "0":
            local[:] = np.arange(length, dtype=np.uint8)
        else:
            cursor = 1
            local[0] = 0
            for role, width in ((1, 5), (2, 4), (3, 5)):
                if cursor + width > length:
                    failures += 1
                    break
                payload_length = int(bits[cursor : cursor + width], 2)
                segment_length = width + payload_length
                if cursor + segment_length > length or segment_length >= 64:
                    failures += 1
                    break
                local[cursor : cursor + segment_length] = (
                    role * 64 + np.arange(segment_length, dtype=np.uint8)
                )
                cursor += segment_length
            if cursor != length:
                failures += 1
        tags[token, :length] = local
        for value in local.tolist():
            role = int(value) // 64
            role_counts[role] += 1
            maximum_position[role] = max(maximum_position[role], int(value) % 64)
    audit = {
        "parse_failures": failures,
        "role_counts": role_counts.tolist(),
        "maximum_position": maximum_position.tolist(),
        "tags_sha256": g713.array_sha256(tags),
    }
    if failures:
        raise RuntimeError(f"invalid executable role parse: {audit}")
    return tags, audit


@njit
def role_key(rolling: np.uint64, tag: int) -> np.uint64:
    salt = np.uint64(tag + 1) * np.uint64(0x9E3779B97F4A7C15)
    return g712.mix64(rolling ^ salt)


@njit
def train_role_table(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    tags: np.ndarray,
    table_bits: int,
) -> tuple:
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    zero = np.zeros(size, dtype=np.uint32)
    one = np.zeros(size, dtype=np.uint32)
    tag_zero = np.zeros(256, dtype=np.uint64)
    tag_one = np.zeros(256, dtype=np.uint64)
    rolling = np.zeros(3, dtype=np.uint64)
    seen = np.zeros(3, dtype=np.int64)
    inserted = 0
    matched = 0
    dropped = 0
    eligible = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for offset in range(length):
            shift = length - 1 - offset
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            tag = int(tags[index, offset])
            role = tag // 64
            if 1 <= role <= 3:
                tape = role - 1
                if bit == 0:
                    tag_zero[tag] += 1
                else:
                    tag_one[tag] += 1
                if seen[tape] >= ROLE_ORDER:
                    eligible += 1
                    key = role_key(rolling[tape], tag)
                    slot, found = g712.locate_slot(keys, used, key, mask)
                    if slot >= 0:
                        if not found:
                            used[slot] = 1
                            keys[slot] = key
                            inserted += 1
                        else:
                            matched += 1
                        if bit == 0:
                            zero[slot] += 1
                        else:
                            one[slot] += 1
                    else:
                        dropped += 1
                rolling[tape] = (rolling[tape] << np.uint64(1)) | np.uint64(bit)
                seen[tape] += 1
    stats = np.asarray([inserted, matched, dropped, eligible], dtype=np.int64)
    return keys, used, zero, one, tag_zero, tag_one, stats


@njit
def raw_probability_one(
    rolling: np.uint64,
    bits_seen: int,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> float:
    result = (float(stats[4]) + 0.5) / (float(stats[3] + stats[4]) + 1.0)
    selected = 0
    if bits_seen >= g712.LONG_ORDER:
        slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
        if found:
            zero = float(long_zero[slot])
            one = float(long_one[slot])
            total = zero + one
            if total >= 2.0:
                result = (one + 0.5) / (total + 1.0)
                selected = 1
    if selected == 0 and bits_seen >= g712.SHORT_ORDER:
        short = int(rolling & np.uint64(len(short_zero) - 1))
        zero = float(short_zero[short])
        one = float(short_one[short])
        total = zero + one
        if total >= 1.0:
            result = (one + 0.5) / (total + 1.0)
    if result < g712.PROBABILITY_FLOOR:
        result = g712.PROBABILITY_FLOOR
    elif result > 1.0 - g712.PROBABILITY_FLOOR:
        result = 1.0 - g712.PROBABILITY_FLOOR
    return result


@njit
def score_grid(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    tags: np.ndarray,
    raw_keys: np.ndarray,
    raw_used: np.ndarray,
    raw_zero: np.ndarray,
    raw_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    raw_stats: np.ndarray,
    role_keys: np.ndarray,
    role_used: np.ndarray,
    role_zero: np.ndarray,
    role_one: np.ndarray,
    tag_zero: np.ndarray,
    tag_one: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    losses = np.zeros(len(alphas), dtype=np.float64)
    raw_rolling = np.uint64(0)
    raw_seen = 0
    role_rolling = np.zeros(3, dtype=np.uint64)
    role_seen = np.zeros(3, dtype=np.int64)
    scored = 0
    active = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for offset in range(length):
            shift = length - 1 - offset
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            tag = int(tags[index, offset])
            role = tag // 64
            raw_p = raw_probability_one(
                raw_rolling, raw_seen, raw_keys, raw_used, raw_zero, raw_one,
                short_zero, short_one, raw_stats,
            )
            raw_logit = math.log(raw_p / (1.0 - raw_p))
            residual = 0.0
            if 1 <= role <= 3:
                tape = role - 1
                if role_seen[tape] >= ROLE_ORDER:
                    key = role_key(role_rolling[tape], tag)
                    slot, found = g712.locate_slot(
                        role_keys, role_used, key, len(role_keys) - 1
                    )
                    if found:
                        zero = float(role_zero[slot])
                        one = float(role_one[slot])
                        total = zero + one
                        if total >= 2.0:
                            prior_zero = float(tag_zero[tag])
                            prior_one = float(tag_one[tag])
                            prior = (prior_one + 0.5) / (prior_zero + prior_one + 1.0)
                            posterior = (one + ROLE_BETA * prior) / (total + ROLE_BETA)
                            if posterior < g712.PROBABILITY_FLOOR:
                                posterior = g712.PROBABILITY_FLOOR
                            elif posterior > 1.0 - g712.PROBABILITY_FLOOR:
                                posterior = 1.0 - g712.PROBABILITY_FLOOR
                            residual = (
                                math.log(posterior / (1.0 - posterior))
                                - math.log(prior / (1.0 - prior))
                            )
                            active += 1
            for alpha_index in range(len(alphas)):
                logit = raw_logit + alphas[alpha_index] * residual
                if logit >= 0.0:
                    mixed = 1.0 / (1.0 + math.exp(-logit))
                else:
                    exp_value = math.exp(logit)
                    mixed = exp_value / (1.0 + exp_value)
                probability = mixed if bit == 1 else 1.0 - mixed
                if probability < g712.PROBABILITY_FLOOR:
                    probability = g712.PROBABILITY_FLOOR
                losses[alpha_index] -= math.log2(probability)
            raw_rolling = (raw_rolling << np.uint64(1)) | np.uint64(bit)
            raw_seen += 1
            if 1 <= role <= 3:
                tape = role - 1
                role_rolling[tape] = (
                    (role_rolling[tape] << np.uint64(1)) | np.uint64(bit)
                )
                role_seen[tape] += 1
            scored += 1
    result = np.empty(len(alphas) + 3, dtype=np.float64)
    result[: len(alphas)] = losses
    result[len(alphas)] = scored
    result[len(alphas) + 1] = active
    result[len(alphas) + 2] = active / max(scored, 1)
    return result


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    raw_table_bits: int,
    role_table_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    tags, tag_audit = codeword_tags(codes, lengths)
    print(f"[ROLE-{name}] train raw and role tapes", flush=True)
    raw_tables = g713.train_tables_variable(train, codes, lengths, raw_table_bits)
    role_tables = train_role_table(train, codes, lengths, tags, role_table_bits)
    *raw_model, raw_stats = raw_tables
    *role_model, role_stats = role_tables
    print(f"[ROLE-{name}] calibrate", flush=True)
    calibration_score = score_grid(
        calibration, codes, lengths, tags,
        *raw_model, raw_stats, *role_model, ALPHA_GRID,
    )
    grid = {
        str(float(alpha)): float(calibration_score[index] / len(calibration))
        for index, alpha in enumerate(ALPHA_GRID)
    }
    selected_index = min(
        range(len(ALPHA_GRID)),
        key=lambda index: (grid[str(float(ALPHA_GRID[index]))], float(ALPHA_GRID[index])),
    )
    selected = float(ALPHA_GRID[selected_index])
    print(f"[ROLE-{name}] test alpha={selected}", flush=True)
    test_score = score_grid(
        test, codes, lengths, tags,
        *raw_model, raw_stats, *role_model, ALPHA_GRID[[0, selected_index]],
    )
    raw_bpc = float(test_score[0] / len(test))
    combined_bpc = float(test_score[1] / len(test))
    raw_attempts = int(raw_stats[0] + raw_stats[1] + raw_stats[2])
    role_attempts = int(role_stats[0] + role_stats[1] + role_stats[2])
    result = {
        "arm": name,
        "selected_alpha": selected,
        "calibration_bpc_by_alpha": grid,
        "raw_parent_bpc": raw_bpc,
        "parallel_role_bpc": combined_bpc,
        "gain_over_raw_parent": raw_bpc - combined_bpc,
        "test_role_active_rate": float(test_score[-1]),
        "raw_hash": {
            "inserted": int(raw_stats[0]),
            "matched": int(raw_stats[1]),
            "dropped": int(raw_stats[2]),
            "drop_rate": float(raw_stats[2] / max(raw_attempts, 1)),
            "load": float(raw_stats[0] / (1 << raw_table_bits)),
        },
        "role_hash": {
            "inserted": int(role_stats[0]),
            "matched": int(role_stats[1]),
            "dropped": int(role_stats[2]),
            "eligible": int(role_stats[3]),
            "drop_rate": float(role_stats[2] / max(role_attempts, 1)),
            "load": float(role_stats[0] / (1 << role_table_bits)),
        },
        "tag_audit": tag_audit,
        "finite": bool(np.isfinite(calibration_score).all() and np.isfinite(test_score).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del raw_tables, role_tables, raw_model, role_model, raw_stats, role_stats
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--calibration-chars", type=int, default=100_000)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--raw-table-bits", type=int, default=24)
    parser.add_argument("--role-table-bits", type=int, default=22)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    if args.train_chars + args.calibration_chars > len(all_train):
        raise ValueError("train plus calibration exceeds corpus")
    train = all_train[: args.train_chars]
    calibration = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test = all_val[: args.validation_chars]
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 200, False,
    )
    if true_audit["roundtrip_failures"] != 0:
        raise RuntimeError(true_audit)
    if not shuffle_audit["pair_multiset_equal"] or not token_audit["pair_multiset_equal"]:
        raise RuntimeError("control changed codeword pair multiset")
    print(
        f"[ROLE-DATA] train={len(train):,} cal={len(calibration):,} "
        f"test={len(test):,} raw=2^{args.raw_table_bits} role=2^{args.role_table_bits}",
        flush=True,
    )
    arms = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        arms[name] = run_arm(
            name, train, calibration, test, codes, lengths,
            args.raw_table_bits, args.role_table_bits,
        )
    true_gain = arms["TRUE"]["gain_over_raw_parent"]
    token_gap = arms["TOKEN"]["parallel_role_bpc"] - arms["TRUE"]["parallel_role_bpc"]
    shuffle_gap = arms["SHUFFLE"]["parallel_role_bpc"] - arms["TRUE"]["parallel_role_bpc"]
    gates = {
        "true_gain_ge_0_10": true_gain >= 0.10,
        "token_minus_true_ge_0_10": token_gap >= 0.10,
        "shuffle_minus_true_ge_0_10": shuffle_gap >= 0.10,
        "true_alpha_positive": arms["TRUE"]["selected_alpha"] > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
        "all_hash_drop_lt_0_01": max(
            max(row["raw_hash"]["drop_rate"], row["role_hash"]["drop_rate"])
            for row in arms.values()
        ) < 0.01,
        "roundtrip": true_audit["roundtrip_failures"] == 0,
        "control_multisets": shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"],
    }
    verdict = (
        "PASS_PARALLEL_ROLE_TAPES_BUILD_GRAMMAR_MODEL"
        if all(gates.values()) else "KILL_PARALLEL_ROLE_TAPES"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": {
            **vars(args),
            "cache": str(args.cache),
            "output": str(args.output),
            "role_order": ROLE_ORDER,
            "role_beta": ROLE_BETA,
            "alpha_grid": ALPHA_GRID.tolist(),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "algorithm": {
            "state": "packed raw64 plus persistent cho64/jung64/jong64 bit tapes",
            "learning": "raw suffix posterior plus grammar-tagged same-role tape log-odds residual",
            "token_id_embedding_hidden_vector": False,
        },
        "arms": arms,
        "comparisons": {
            "raw_parent_minus_true": true_gain,
            "token_minus_true": token_gap,
            "shuffle_minus_true": shuffle_gap,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": g713.file_sha256(Path(__file__)),
            "source_713_sha256": g713.file_sha256(Path(g713.__file__)),
            "encoder_sha256": g713.file_sha256(ROOT / "glim_encoder.py"),
            "cache_sha256": g713.file_sha256(args.cache),
            "train_sha256": g713.array_sha256(train),
            "calibration_sha256": g713.array_sha256(calibration),
            "test_sha256": g713.array_sha256(test),
            "true_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[ROLE] parent={arms['TRUE']['raw_parent_bpc']:.6f} "
        f"true={arms['TRUE']['parallel_role_bpc']:.6f} gain={true_gain:+.6f} "
        f"token_gap={token_gap:+.6f} shuffle_gap={shuffle_gap:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
