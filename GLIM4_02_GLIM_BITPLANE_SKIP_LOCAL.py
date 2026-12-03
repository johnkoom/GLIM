#!/usr/bin/env python3
"""GLIM4-02: character-aligned GLIM-58 bitplane skip, no 64-bit exact key."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from glim_encoder import (
    CHO_LEN_BITS,
    CHO_SLOT_BITS,
    JONG_LEN_BITS,
    JONG_SLOT_BITS,
    JUNG_LEN_BITS,
    JUNG_SLOT_BITS,
    TOTAL_BITS,
    encode_syllable,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_02_GLIM_BITPLANE_SKIP_SMOKE.json"
SCHEMA = "GLIM4_02_GLIM_BITPLANE_SKIP_V1"
SEED = 40_202_580
LAGS = (1, 2, 3, 4, 8, 16)
SLOTS = (
    (0, CHO_LEN_BITS),
    (CHO_LEN_BITS, CHO_LEN_BITS + CHO_SLOT_BITS),
    (
        CHO_LEN_BITS + CHO_SLOT_BITS,
        CHO_LEN_BITS + CHO_SLOT_BITS + JUNG_LEN_BITS,
    ),
    (
        CHO_LEN_BITS + CHO_SLOT_BITS + JUNG_LEN_BITS,
        CHO_LEN_BITS + CHO_SLOT_BITS + JUNG_LEN_BITS + JUNG_SLOT_BITS,
    ),
    (
        CHO_LEN_BITS + CHO_SLOT_BITS + JUNG_LEN_BITS + JUNG_SLOT_BITS,
        CHO_LEN_BITS + CHO_SLOT_BITS + JUNG_LEN_BITS + JUNG_SLOT_BITS + JONG_LEN_BITS,
    ),
    (
        CHO_LEN_BITS + CHO_SLOT_BITS + JUNG_LEN_BITS + JUNG_SLOT_BITS + JONG_LEN_BITS,
        TOTAL_BITS,
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def is_hangul(character: str) -> bool:
    return len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3


def slot_pairs() -> tuple[np.ndarray, np.ndarray]:
    # Same GLIM-58 index across time. Slot cartesian products overcount
    # dependent bits and are not a new address; they were a scoring bug.
    positions = np.arange(TOTAL_BITS, dtype=np.int16)
    return positions, positions.copy()


PAIR_SRC, PAIR_DST = slot_pairs()
N_PAIR = int(len(PAIR_SRC))
N_LAG = len(LAGS)
MAX_LAG = max(LAGS)


def hangul_codes(chars: list[str]) -> np.ndarray:
    codes = np.zeros(len(chars), dtype=np.uint64)
    for index, character in enumerate(chars):
        if not is_hangul(character):
            continue
        bits = encode_syllable(character)
        if bits is None or len(bits) != TOTAL_BITS:
            raise RuntimeError(f"GLIM-58 encode failed: {character!r}")
        codes[index] = np.uint64(int(bits, 2))
    return codes


def token_codes(n_vocab: int) -> np.ndarray:
    if n_vocab >= (1 << TOTAL_BITS):
        raise RuntimeError("vocab does not fit in 58 bits")
    return np.arange(n_vocab, dtype=np.uint64)


def shuffle_hangul_codes(
    true_codes: np.ndarray,
    chars: list[str],
    frequency: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    codes = true_codes.copy()
    active = np.asarray(
        [index for index, character in enumerate(chars) if is_hangul(character)],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    ordered = active[np.lexsort((active, frequency[active]))]
    moved = 0
    for bucket in np.array_split(ordered, 8):
        if len(bucket) < 2:
            continue
        donor = np.roll(bucket, 1)
        codes[bucket] = true_codes[donor]
        moved += int(np.count_nonzero(bucket != donor))
    return codes, {
        "frequency_binned": True,
        "moved_rate": float(moved / max(len(active), 1)),
        "codes_sha256": array_sha256(codes),
    }


def bits_from_codes(ids: np.ndarray, codes: np.ndarray) -> np.ndarray:
    values = codes[ids]
    shifts = np.arange(TOTAL_BITS - 1, -1, -1, dtype=np.uint64)
    return ((values[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.uint8)


def train_counts(bits: np.ndarray) -> np.ndarray:
    counts = np.zeros((N_LAG, N_PAIR, 2, 2), dtype=np.int64)
    n_seq = len(bits)
    for lag_index, lag in enumerate(LAGS):
        if n_seq <= lag:
            continue
        prev = bits[: n_seq - lag]
        nxt = bits[lag:]
        for pair_index, (src, dst) in enumerate(zip(PAIR_SRC.tolist(), PAIR_DST.tolist())):
            np.add.at(
                counts[lag_index, pair_index],
                (prev[:, src], nxt[:, dst]),
                1,
            )
    return counts


def unigram(ids: np.ndarray, vocab: int) -> np.ndarray:
    counts = np.bincount(ids, minlength=vocab).astype(np.float64)
    return (counts + 0.5) / (counts.sum() + 0.5 * vocab)


def bit_prob_one(
    bits: np.ndarray,
    counts: np.ndarray,
    lag_mask: np.ndarray,
) -> np.ndarray:
    n_seq = len(bits)
    ones = np.zeros((n_seq, TOTAL_BITS), dtype=np.float64)
    total = np.zeros((n_seq, TOTAL_BITS), dtype=np.float64)
    for lag_index, lag in enumerate(LAGS):
        if not lag_mask[lag_index] or n_seq <= lag:
            continue
        prev = bits[: n_seq - lag]
        for pair_index, (src, dst) in enumerate(zip(PAIR_SRC.tolist(), PAIR_DST.tolist())):
            prev_bit = prev[:, src]
            slot = counts[lag_index, pair_index]
            ones[lag:, dst] += slot[prev_bit, 1]
            total[lag:, dst] += slot[prev_bit].sum(axis=1)
    return (ones + 1.0) / (total + 2.0)


def character_bpc(
    ids: np.ndarray,
    vocab_bits: np.ndarray,
    unigram_prob: np.ndarray,
    p_one: np.ndarray,
) -> dict[str, float]:
    start = MAX_LAG
    targets = ids[start:]
    p = np.clip(p_one[start:], 0.02, 0.98)
    log_one = np.log2(p)
    log_zero = np.log2(1.0 - p)
    vocab_one = vocab_bits.astype(np.float64)
    vocab_zero = 1.0 - vocab_one
    bit_logp = log_one @ vocab_one.T + log_zero @ vocab_zero.T
    scores = np.log2(unigram_prob)[None, :] + (bit_logp / float(TOTAL_BITS))
    normalizer = np.log2(np.exp2(scores - scores.max(axis=1, keepdims=True)).sum(axis=1))
    normalizer += scores.max(axis=1)
    chosen = scores[np.arange(len(targets)), targets]
    unigram_chosen = np.log2(unigram_prob[targets])
    unigram_z = math.log2(unigram_prob.sum())
    return {
        "learned_bpc": float((normalizer - chosen).mean()),
        "unigram_bpc": float((unigram_z - unigram_chosen).mean()),
        "positions": int(len(targets)),
    }


def fit_arm(
    name: str,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    codes: np.ndarray,
    vocab: int,
) -> dict[str, Any]:
    print(f"[GLIM4-02-{name}] encode GLIM-58 frames", flush=True)
    train_bits = bits_from_codes(train_ids, codes)
    val_bits = bits_from_codes(val_ids, codes)
    vocab_bits = bits_from_codes(np.arange(vocab, dtype=np.int64), codes)
    print(f"[GLIM4-02-{name}] count same-slot bit skips", flush=True)
    counts = train_counts(train_bits)
    uni = unigram(train_ids, vocab)
    full_mask = np.ones(N_LAG, dtype=np.bool_)
    near_mask = np.asarray([lag < 4 for lag in LAGS], dtype=np.bool_)
    print(f"[GLIM4-02-{name}] score", flush=True)
    full = character_bpc(val_ids, vocab_bits, uni, bit_prob_one(val_bits, counts, full_mask))
    near = character_bpc(val_ids, vocab_bits, uni, bit_prob_one(val_bits, counts, near_mask))
    return {
        "arm": name,
        "learned_bpc": full["learned_bpc"],
        "unigram_bpc": full["unigram_bpc"],
        "near_only_bpc": near["learned_bpc"],
        "far_gain_bpc": near["learned_bpc"] - full["learned_bpc"],
        "unigram_gain_bpc": full["unigram_bpc"] - full["learned_bpc"],
        "positions": full["positions"],
        "nonzero_cells": int(np.count_nonzero(counts)),
        "table_bytes": int(counts.nbytes),
        "codes_sha256": array_sha256(codes),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=20_000)
    parser.add_argument("--val-chars", type=int, default=5_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train_ids = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    val_ids = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    frequency = np.bincount(train_ids, minlength=len(chars))
    true_codes = hangul_codes(chars)
    shuffle_codes, shuffle_audit = shuffle_hangul_codes(
        true_codes, chars, frequency, SEED
    )
    token = token_codes(len(chars))
    # Non-hangul keep a tiny identity so specials are not all-zero collisions.
    specials = np.asarray(
        [index for index, character in enumerate(chars) if not is_hangul(character)],
        dtype=np.int64,
    )
    true_codes[specials] = np.uint64(specials + 1)
    shuffle_codes[specials] = true_codes[specials]

    arms = {
        "TRUE": fit_arm("TRUE", train_ids, val_ids, true_codes, len(chars)),
        "SHUFFLE": fit_arm("SHUFFLE", train_ids, val_ids, shuffle_codes, len(chars)),
        "TOKEN": fit_arm("TOKEN", train_ids, val_ids, token, len(chars)),
    }
    true_row = arms["TRUE"]
    gates = {
        "true_beats_unigram": true_row["unigram_gain_bpc"] > 0.0,
        "true_beats_shuffle": true_row["learned_bpc"] < arms["SHUFFLE"]["learned_bpc"],
        "true_beats_token": true_row["learned_bpc"] < arms["TOKEN"]["learned_bpc"],
        "far_bits_used": true_row["far_gain_bpc"] > 0.0,
        "table_under_8mb": true_row["table_bytes"] < 8 * 1024 * 1024,
        "glim58_layout": TOTAL_BITS == 58,
        "no_embedding": True,
    }
    verdict = (
        "PASS_GLIM4_02_BITPLANE_SKIP"
        if all(gates.values())
        else "HOLD_GLIM4_02_BITPLANE_SKIP"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "algorithm": {
            "state": "character-aligned GLIM v2 58-bit frames",
            "address": "aligned GLIM-58 bit q at lags 1/2/3/4/8/16",
            "not": "cho/jung/jong identity table, 64-bit exact key, word ledger",
            "float_boundary": "Laplace and log2 reporting only",
        },
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "lags": list(LAGS),
            "pairs": N_PAIR,
            "slots": [list(slot) for slot in SLOTS],
        },
        "provenance": {
            "cache_sha256": sha256_file(args.cache),
            "train_sha256": array_sha256(train_ids),
            "val_sha256": array_sha256(val_ids),
            "shuffle_audit": shuffle_audit,
        },
        "arms": arms,
        "true_minus_shuffle_bpc": arms["SHUFFLE"]["learned_bpc"] - true_row["learned_bpc"],
        "true_minus_token_bpc": arms["TOKEN"]["learned_bpc"] - true_row["learned_bpc"],
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, row in arms.items():
        print(
            f"[{name}] bpc={row['learned_bpc']:.6f} "
            f"vs_uni={row['unigram_gain_bpc']:+.6f} "
            f"far={row['far_gain_bpc']:+.6f}",
            flush=True,
        )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
