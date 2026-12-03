#!/usr/bin/env python3
"""GLIM3-712: raw reversible GLIM-frame bitstream language-model gate."""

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

import GLIM3_709_MULTI_HORIZON_TEMPORAL_EVENT_ADDRESS_AUDIT as g709
from glim_encoder import decode_syllable, encode_syllable


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM3_712_GFBM_1M_AUDIT.json"
EXPERIMENT = "GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_V1"
SEED = 712_101
FRAME_BITS = 64
SHORT_ORDER = 20
LONG_ORDER = 64
PROBABILITY_FLOOR = 1e-12


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def multiset_sha256(value: np.ndarray) -> str:
    return array_sha256(np.sort(value))


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[712-SAVE] {path.resolve()}", flush=True)


def is_hangul(character: str) -> bool:
    return len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3


def true_frames(chars: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    frames = np.zeros(len(chars), dtype=np.uint64)
    specials = 0
    roundtrip_failures = 0
    for token, character in enumerate(chars):
        if is_hangul(character):
            bits = encode_syllable(character)
            if decode_syllable(bits) != character:
                roundtrip_failures += 1
            frames[token] = np.uint64((1 << 63) | (int(bits, 2) << 5))
        else:
            specials += 1
            frames[token] = np.uint64(specials)
    return frames, {
        "vocab": len(chars),
        "hangul": int(sum(is_hangul(character) for character in chars)),
        "specials": specials,
        "unique_frames": int(len(np.unique(frames))),
        "roundtrip_failures": roundtrip_failures,
        "frames_sha256": array_sha256(frames),
    }


def permuted_frames(
    source: np.ndarray,
    chars: list[str],
    frequency: np.ndarray,
    seed: int,
    frequency_binned: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    active = np.asarray([index for index, character in enumerate(chars) if is_hangul(character)], dtype=np.int64)
    result = source.copy()
    rng = np.random.default_rng(seed)
    if frequency_binned:
        ordered = active[np.lexsort((active, frequency[active]))]
        buckets = np.array_split(ordered, 8)
    else:
        buckets = [active]
    moved = 0
    for bucket in buckets:
        target = bucket.copy()
        rng.shuffle(target)
        donor = np.roll(target, 1)
        result[target] = source[donor]
        moved += int(np.count_nonzero(target != donor))
    return result, {
        "frequency_binned": frequency_binned,
        "moved_rate": float(moved / len(active)),
        "full_multiset_equal": multiset_sha256(source) == multiset_sha256(result),
        "hangul_multiset_equal": multiset_sha256(source[active]) == multiset_sha256(result[active]),
        "frames_sha256": array_sha256(result),
    }


@njit
def mix64(value: np.uint64) -> np.uint64:
    value ^= value >> np.uint64(30)
    value *= np.uint64(0xBF58476D1CE4E5B9)
    value ^= value >> np.uint64(27)
    value *= np.uint64(0x94D049BB133111EB)
    value ^= value >> np.uint64(31)
    return value


@njit
def locate_slot(
    keys: np.ndarray, used: np.ndarray, key: np.uint64, mask: int,
) -> tuple[int, bool]:
    slot = np.int64(mix64(key) & np.uint64(mask))
    for _ in range(8):
        if used[slot] == 0:
            return slot, False
        if keys[slot] == key:
            return slot, True
        slot = (slot + np.int64(1)) & np.int64(mask)
    return -1, False


@njit
def train_tables(
    ids: np.ndarray, frames: np.ndarray, table_bits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    long_zero = np.zeros(size, dtype=np.uint32)
    long_one = np.zeros(size, dtype=np.uint32)
    short_size = 1 << SHORT_ORDER
    short_zero = np.zeros(short_size, dtype=np.uint32)
    short_one = np.zeros(short_size, dtype=np.uint32)
    rolling = np.uint64(0)
    bits_seen = 0
    inserted = 0
    matched = 0
    dropped = 0
    global_zero = 0
    global_one = 0
    short_mask = short_size - 1
    for token in ids:
        frame = frames[int(token)]
        for shift in range(FRAME_BITS - 1, -1, -1):
            bit = int((frame >> np.uint64(shift)) & np.uint64(1))
            if bits_seen >= LONG_ORDER:
                slot, found = locate_slot(keys, used, rolling, mask)
                if slot >= 0:
                    if not found:
                        used[slot] = 1
                        keys[slot] = rolling
                        inserted += 1
                    else:
                        matched += 1
                    if bit == 0:
                        long_zero[slot] += 1
                    else:
                        long_one[slot] += 1
                else:
                    dropped += 1
            if bits_seen >= SHORT_ORDER:
                short = int(rolling & np.uint64(short_mask))
                if bit == 0:
                    short_zero[short] += 1
                else:
                    short_one[short] += 1
            if bit == 0:
                global_zero += 1
            else:
                global_one += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
    stats = np.asarray(
        [inserted, matched, dropped, global_zero, global_one, bits_seen],
        dtype=np.int64,
    )
    return keys, used, long_zero, long_one, short_zero, short_one, stats


@njit
def score_tables(
    ids: np.ndarray,
    frames: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    train_stats: np.ndarray,
) -> np.ndarray:
    mask = len(keys) - 1
    short_mask = len(short_zero) - 1
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    global_probability_one = (global_one + 0.5) / (global_zero + global_one + 1.0)
    rolling = np.uint64(0)
    bits_seen = 0
    loss_bits = 0.0
    long_reads = 0
    short_reads = 0
    global_reads = 0
    scored = 0
    for token in ids:
        frame = frames[int(token)]
        for shift in range(FRAME_BITS - 1, -1, -1):
            bit = int((frame >> np.uint64(shift)) & np.uint64(1))
            probability_one = global_probability_one
            used_model = 0
            if bits_seen >= LONG_ORDER:
                slot, found = locate_slot(keys, used, rolling, mask)
                if found:
                    zero = float(long_zero[slot])
                    one = float(long_one[slot])
                    total = zero + one
                    if total >= 2.0:
                        probability_one = (one + 0.5) / (total + 1.0)
                        used_model = 2
            if used_model == 0 and bits_seen >= SHORT_ORDER:
                short = int(rolling & np.uint64(short_mask))
                zero = float(short_zero[short])
                one = float(short_one[short])
                total = zero + one
                if total >= 1.0:
                    probability_one = (one + 0.5) / (total + 1.0)
                    used_model = 1
            if used_model == 2:
                long_reads += 1
            elif used_model == 1:
                short_reads += 1
            else:
                global_reads += 1
            probability = probability_one if bit == 1 else 1.0 - probability_one
            if probability < PROBABILITY_FLOOR:
                probability = PROBABILITY_FLOOR
            loss_bits -= math.log2(probability)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            scored += 1
    return np.asarray(
        [loss_bits, scored, long_reads, short_reads, global_reads], dtype=np.float64,
    )


def run_arm(
    name: str,
    train: np.ndarray,
    val: np.ndarray,
    frames: np.ndarray,
    table_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    tables = train_tables(train, frames, table_bits)
    *model_tables, stats = tables
    score = score_tables(val, frames, *model_tables, stats)
    total_attempts = int(stats[0] + stats[1] + stats[2])
    result = {
        "bpc": float(score[0] / len(val)),
        "validation_bits": int(score[1]),
        "long_read_rate": float(score[2] / score[1]),
        "short_read_rate": float(score[3] / score[1]),
        "global_read_rate": float(score[4] / score[1]),
        "hash_inserted": int(stats[0]),
        "hash_matched_updates": int(stats[1]),
        "hash_dropped_updates": int(stats[2]),
        "hash_insertion_drop_rate": float(stats[2] / max(total_attempts, 1)),
        "hash_load": float(stats[0] / (1 << table_bits)),
        "train_zero_bits": int(stats[3]),
        "train_one_bits": int(stats[4]),
        "finite": bool(np.isfinite(score).all()),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    print(f"[712-SCORE] {name}={result['bpc']:.6f} long={result['long_read_rate']:.3f} drop={result['hash_insertion_drop_rate']:.5f}", flush=True)
    del tables, model_tables, stats, score
    gc.collect()
    return result


def token_bigram_score(train: np.ndarray, val: np.ndarray, vocab: int) -> float:
    probability = g709.bigram_probability(train, vocab)
    loss = -np.log2(probability[val[:-1], val[1:]].astype(np.float64))
    return float(loss.mean())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--table-bits", type=int, default=24)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    if args.train_chars > len(all_train) or args.validation_chars > len(all_val):
        raise ValueError("requested split exceeds corpus")
    train = all_train[: args.train_chars]
    val = all_val[: args.validation_chars]
    frequency = np.bincount(train, minlength=vocab)
    true, true_audit = true_frames(chars)
    shuffled, shuffle_audit = permuted_frames(
        true, chars, frequency, args.seed + 100, frequency_binned=True,
    )
    token, token_audit = permuted_frames(
        true, chars, frequency, args.seed + 200, frequency_binned=False,
    )
    if true_audit["unique_frames"] != vocab or true_audit["roundtrip_failures"] != 0:
        raise RuntimeError(f"invalid true frame audit: {true_audit}")
    if not shuffle_audit["full_multiset_equal"] or not token_audit["full_multiset_equal"]:
        raise RuntimeError("control changed frame multiset")
    print(f"[712-DATA] vocab={vocab} train={len(train):,} val={len(val):,} table=2^{args.table_bits}", flush=True)

    scores = {
        "TRUE": run_arm("TRUE", train, val, true, args.table_bits),
        "SHUFFLE": run_arm("SHUFFLE", train, val, shuffled, args.table_bits),
        "TOKEN": run_arm("TOKEN", train, val, token, args.table_bits),
    }
    scores["TOKEN_BIGRAM"] = {
        "bpc": token_bigram_score(train, val, vocab),
        "finite": True,
    }
    margins = {
        name: float(scores[name]["bpc"] - scores["TRUE"]["bpc"])
        for name in ("SHUFFLE", "TOKEN")
    }
    bigram_gap = float(scores["TRUE"]["bpc"] - scores["TOKEN_BIGRAM"]["bpc"])
    gates = {
        "all_finite": all(bool(row["finite"]) for row in scores.values()),
        "shuffle_minus_true_ge_0_15": margins["SHUFFLE"] >= 0.15,
        "token_minus_true_ge_0_15": margins["TOKEN"] >= 0.15,
        "true_minus_bigram_le_0_15": bigram_gap <= 0.15,
        "true_bpc_le_5_25": float(scores["TRUE"]["bpc"]) <= 5.25,
        "hash_drop_lt_0_01": max(
            float(scores[name]["hash_insertion_drop_rate"])
            for name in ("TRUE", "SHUFFLE", "TOKEN")
        ) < 0.01,
        "unique_roundtrip": true_audit["unique_frames"] == vocab and true_audit["roundtrip_failures"] == 0,
        "control_multisets": bool(
            shuffle_audit["full_multiset_equal"] and token_audit["full_multiset_equal"]
        ),
        "controls_moved": shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0,
    }
    verdict = "GFBM_1M_GATE_PASS_OPEN_10M" if all(gates.values()) else "KILL_GFBM_1M_GATE_FAIL"
    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": args.seed,
            "frame_bits": FRAME_BITS,
            "short_order": SHORT_ORDER,
            "long_order": LONG_ORDER,
            "long_min_count": 2,
            "hash_table_bits": args.table_bits,
            "hash_probes": 8,
            "train_chars": len(train),
            "validation_chars": len(val),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "provenance": {
            "code_sha256": file_sha256(Path(__file__)),
            "encoder_sha256": file_sha256(ROOT / "glim_encoder.py"),
            "cache_sha256": file_sha256(args.cache),
            "train_sha256": array_sha256(train),
            "validation_sha256": array_sha256(val),
        },
        "frame_audit": {
            "TRUE": true_audit,
            "SHUFFLE": shuffle_audit,
            "TOKEN": token_audit,
        },
        "scores": scores,
        "control_minus_true_bpc": margins,
        "true_minus_token_bigram_bpc": bigram_gap,
        "gates": gates,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Raw GLIM frame bitstream 1M CPU gate; not CTW novelty, 10M/3-seed, packed speed or Transformer victory.",
    }
    save_once(args.output, result)
    print(json.dumps({
        "verdict": verdict,
        "scores": {name: row["bpc"] for name, row in scores.items()},
        "control_minus_true_bpc": margins,
        "true_minus_token_bigram_bpc": bigram_gap,
        "gates": gates,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
