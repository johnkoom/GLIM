#!/usr/bin/env python3
"""GLIM3-713: padding-free reversible GLIM executable-bit stream gate."""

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
from glim_encoder import (
    CHO_LEN_BITS,
    CHO_SLOT_BITS,
    JONG_LEN_BITS,
    JONG_SLOT_BITS,
    JUNG_LEN_BITS,
    JUNG_SLOT_BITS,
    decode_syllable,
    decompose_syllable,
    get_consonant_bits,
    get_vowel_bits,
    int_to_bits,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM3_713_GVES_1M_AUDIT.json"
EXPERIMENT = "GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_V1"
SEED = 713_101
BPC_LIMIT = 5.25


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def pair_multiset_sha256(codes: np.ndarray, lengths: np.ndarray) -> str:
    order = np.lexsort((codes, lengths))
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(lengths[order]).tobytes())
    digest.update(np.ascontiguousarray(codes[order]).tobytes())
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[713-SAVE] {path.resolve()}", flush=True)


def encode_variable(character: str, special_id: int | None = None) -> str:
    if g712.is_hangul(character):
        cho, jung, jong = decompose_syllable(character)
        cho_payload = get_consonant_bits(cho)
        jung_payload = get_vowel_bits(jung)
        jong_payload = get_consonant_bits(jong) if jong else ""
        return (
            "1"
            + int_to_bits(len(cho_payload), CHO_LEN_BITS) + cho_payload
            + int_to_bits(len(jung_payload), JUNG_LEN_BITS) + jung_payload
            + int_to_bits(len(jong_payload), JONG_LEN_BITS) + jong_payload
        )
    if special_id is None or not 1 <= special_id <= 15:
        raise ValueError("special id must fit nonzero 4-bit field")
    return "0" + int_to_bits(special_id, 4)


def decode_variable(bits: str, specials: dict[int, str]) -> str:
    if bits[0] == "0":
        return specials[int(bits[1:], 2)]
    cursor = 1
    cho_len_bits = bits[cursor : cursor + CHO_LEN_BITS]
    cho_len = int(cho_len_bits, 2)
    cursor += CHO_LEN_BITS
    cho_payload = bits[cursor : cursor + cho_len]
    cursor += cho_len
    jung_len_bits = bits[cursor : cursor + JUNG_LEN_BITS]
    jung_len = int(jung_len_bits, 2)
    cursor += JUNG_LEN_BITS
    jung_payload = bits[cursor : cursor + jung_len]
    cursor += jung_len
    jong_len_bits = bits[cursor : cursor + JONG_LEN_BITS]
    jong_len = int(jong_len_bits, 2)
    cursor += JONG_LEN_BITS
    jong_payload = bits[cursor : cursor + jong_len]
    cursor += jong_len
    if cursor != len(bits):
        raise ValueError("variable frame has trailing bits")
    fixed = (
        cho_len_bits + cho_payload.ljust(CHO_SLOT_BITS, "0")
        + jung_len_bits + jung_payload.ljust(JUNG_SLOT_BITS, "0")
        + jong_len_bits + jong_payload.ljust(JONG_SLOT_BITS, "0")
    )
    return decode_syllable(fixed)


def true_codewords(chars: list[str]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    codes = np.zeros(len(chars), dtype=np.uint64)
    lengths = np.zeros(len(chars), dtype=np.uint8)
    specials: dict[int, str] = {}
    next_special = 1
    failures = 0
    for token, character in enumerate(chars):
        special_id = None
        if not g712.is_hangul(character):
            special_id = next_special
            specials[next_special] = character
            next_special += 1
        bits = encode_variable(character, special_id)
        codes[token] = np.uint64(int(bits, 2))
        lengths[token] = np.uint8(len(bits))
        if decode_variable(bits, specials) != character:
            failures += 1
    pairs = np.stack((lengths.astype(np.uint64), codes), axis=1)
    return codes, lengths, {
        "vocab": len(chars),
        "hangul": int(sum(g712.is_hangul(character) for character in chars)),
        "specials": len(specials),
        "unique_code_length_pairs": int(len(np.unique(pairs, axis=0))),
        "roundtrip_failures": failures,
        "minimum_bits": int(lengths.min()),
        "maximum_bits": int(lengths.max()),
        "mean_vocab_bits": float(lengths.mean()),
        "codes_sha256": array_sha256(codes),
        "lengths_sha256": array_sha256(lengths),
    }


def permuted_codewords(
    codes: np.ndarray,
    lengths: np.ndarray,
    chars: list[str],
    frequency: np.ndarray,
    seed: int,
    frequency_binned: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    active = np.asarray([index for index, character in enumerate(chars) if g712.is_hangul(character)], dtype=np.int64)
    result_codes = codes.copy()
    result_lengths = lengths.copy()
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
        result_codes[target] = codes[donor]
        result_lengths[target] = lengths[donor]
        moved += int(np.count_nonzero(target != donor))
    return result_codes, result_lengths, {
        "frequency_binned": frequency_binned,
        "moved_rate": float(moved / len(active)),
        "pair_multiset_equal": pair_multiset_sha256(codes, lengths) == pair_multiset_sha256(result_codes, result_lengths),
        "codes_sha256": array_sha256(result_codes),
        "lengths_sha256": array_sha256(result_lengths),
    }


@njit
def train_tables_variable(
    ids: np.ndarray, codes: np.ndarray, lengths: np.ndarray, table_bits: int,
) -> tuple:
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    long_zero = np.zeros(size, dtype=np.uint32)
    long_one = np.zeros(size, dtype=np.uint32)
    short_size = 1 << g712.SHORT_ORDER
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
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bits_seen >= g712.LONG_ORDER:
                slot, found = g712.locate_slot(keys, used, rolling, mask)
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
            if bits_seen >= g712.SHORT_ORDER:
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
    stats = np.asarray([inserted, matched, dropped, global_zero, global_one, bits_seen], dtype=np.int64)
    return keys, used, long_zero, long_one, short_zero, short_one, stats


@njit
def score_tables_variable(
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
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            probability_one = global_probability_one
            used_model = 0
            if bits_seen >= g712.LONG_ORDER:
                slot, found = g712.locate_slot(keys, used, rolling, mask)
                if found:
                    zero = float(long_zero[slot])
                    one = float(long_one[slot])
                    total = zero + one
                    if total >= 2.0:
                        probability_one = (one + 0.5) / (total + 1.0)
                        used_model = 2
            if used_model == 0 and bits_seen >= g712.SHORT_ORDER:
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
            if probability < g712.PROBABILITY_FLOOR:
                probability = g712.PROBABILITY_FLOOR
            loss_bits -= math.log2(probability)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            scored += 1
    return np.asarray([loss_bits, scored, long_reads, short_reads, global_reads], dtype=np.float64)


def run_arm(
    name: str,
    train: np.ndarray,
    val: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    table_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    tables = train_tables_variable(train, codes, lengths, table_bits)
    *model_tables, stats = tables
    score = score_tables_variable(val, codes, lengths, *model_tables, stats)
    total_attempts = int(stats[0] + stats[1] + stats[2])
    result = {
        "bpc": float(score[0] / len(val)),
        "validation_bits": int(score[1]),
        "mean_validation_bits_per_char": float(score[1] / len(val)),
        "long_read_rate": float(score[2] / score[1]),
        "short_read_rate": float(score[3] / score[1]),
        "global_read_rate": float(score[4] / score[1]),
        "hash_inserted": int(stats[0]),
        "hash_matched_updates": int(stats[1]),
        "hash_dropped_updates": int(stats[2]),
        "hash_insertion_drop_rate": float(stats[2] / max(total_attempts, 1)),
        "hash_load": float(stats[0] / (1 << table_bits)),
        "finite": bool(np.isfinite(score).all()),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    print(f"[713-SCORE] {name}={result['bpc']:.6f} bits/ch={result['mean_validation_bits_per_char']:.2f} long={result['long_read_rate']:.3f}", flush=True)
    del tables, model_tables, stats, score
    gc.collect()
    return result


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
    true_codes, true_lengths, true_audit = true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 100, True,
    )
    token_codes, token_lengths, token_audit = permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 200, False,
    )
    if true_audit["unique_code_length_pairs"] != vocab or true_audit["roundtrip_failures"] != 0:
        raise RuntimeError(f"invalid variable code audit: {true_audit}")
    if not shuffle_audit["pair_multiset_equal"] or not token_audit["pair_multiset_equal"]:
        raise RuntimeError("control changed codeword-length multiset")
    print(f"[713-DATA] vocab={vocab} train={len(train):,} val={len(val):,} table=2^{args.table_bits}", flush=True)

    scores = {
        "TRUE": run_arm("TRUE", train, val, true_codes, true_lengths, args.table_bits),
        "SHUFFLE": run_arm("SHUFFLE", train, val, shuffle_codes, shuffle_lengths, args.table_bits),
        "TOKEN": run_arm("TOKEN", train, val, token_codes, token_lengths, args.table_bits),
    }
    scores["TOKEN_BIGRAM"] = {
        "bpc": g712.token_bigram_score(train, val, vocab),
        "finite": True,
    }
    margins = {name: float(scores[name]["bpc"] - scores["TRUE"]["bpc"]) for name in ("SHUFFLE", "TOKEN")}
    bigram_gap = float(scores["TRUE"]["bpc"] - scores["TOKEN_BIGRAM"]["bpc"])
    gates = {
        "all_finite": all(bool(row["finite"]) for row in scores.values()),
        "shuffle_minus_true_ge_0_15": margins["SHUFFLE"] >= 0.15,
        "token_minus_true_ge_0_15": margins["TOKEN"] >= 0.15,
        "true_minus_bigram_le_0_15": bigram_gap <= 0.15,
        "true_bpc_le_5_25": float(scores["TRUE"]["bpc"]) <= BPC_LIMIT,
        "hash_drop_lt_0_01": max(float(scores[name]["hash_insertion_drop_rate"]) for name in ("TRUE", "SHUFFLE", "TOKEN")) < 0.01,
        "unique_roundtrip": true_audit["unique_code_length_pairs"] == vocab and true_audit["roundtrip_failures"] == 0,
        "control_multisets": bool(shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]),
        "controls_moved": shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0,
    }
    verdict = "GVES_1M_GATE_PASS_OPEN_10M" if all(gates.values()) else "KILL_GVES_1M_GATE_FAIL"
    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": args.seed,
            "short_order": g712.SHORT_ORDER,
            "long_order": g712.LONG_ORDER,
            "long_min_count": 2,
            "hash_table_bits": args.table_bits,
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
        "code_audit": {
            "TRUE": true_audit,
            "SHUFFLE": shuffle_audit,
            "TOKEN": token_audit,
        },
        "scores": scores,
        "control_minus_true_bpc": margins,
        "true_minus_token_bigram_bpc": bigram_gap,
        "gates": gates,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Padding-free GLIM executable-bit 1M CPU gate; not 10M/3-seed, packed speed or Transformer victory.",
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
