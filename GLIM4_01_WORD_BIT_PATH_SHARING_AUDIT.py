#!/usr/bin/env python3
"""Audit canonical GLIM sharing in boundary-reset raw-bit word paths."""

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
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_WORD_BIT_PATH_SHARING_100K.json"
SCHEMA = "GLIM4_01_WORD_BIT_PATH_SHARING_V1"
SEED = 40_101_604


@njit
def train_trie(
    ids: np.ndarray, codes: np.ndarray, lengths: np.ndarray, boundary: np.ndarray,
) -> tuple:
    maximum_nodes = 1
    for token in ids:
        maximum_nodes += int(lengths[int(token)])
    child_zero = np.full(maximum_nodes, -1, dtype=np.int32)
    child_one = np.full(maximum_nodes, -1, dtype=np.int32)
    count_zero = np.zeros(maximum_nodes, dtype=np.uint32)
    count_one = np.zeros(maximum_nodes, dtype=np.uint32)
    nodes = 1
    state = 0
    global_zero = 0
    global_one = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bit == 0:
                count_zero[state] += 1
                global_zero += 1
                child = int(child_zero[state])
                if child < 0:
                    child = nodes
                    nodes += 1
                    child_zero[state] = child
            else:
                count_one[state] += 1
                global_one += 1
                child = int(child_one[state])
                if child < 0:
                    child = nodes
                    nodes += 1
                    child_one[state] = child
            state = child
        if boundary[index]:
            state = 0
    stats = np.asarray([nodes, global_zero, global_one], dtype=np.int64)
    return (
        child_zero[:nodes], child_one[:nodes], count_zero[:nodes], count_one[:nodes], stats,
    )


@njit
def score_trie(
    ids: np.ndarray,
    oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    boundary: np.ndarray,
    child_zero: np.ndarray,
    child_one: np.ndarray,
    count_zero: np.ndarray,
    count_one: np.ndarray,
    stats: np.ndarray,
) -> np.ndarray:
    global_zero = float(stats[1])
    global_one = float(stats[2])
    global_p_one = (global_one + 0.5) / (global_zero + global_one + 1.0)
    state = 0
    state_valid = True
    loss = 0.0
    global_loss = 0.0
    oov_loss = 0.0
    oov_global_loss = 0.0
    trie_reads = 0
    oov_trie_reads = 0
    bits = 0
    oov_bits = 0
    for position in range(len(ids)):
        index = int(ids[position])
        code = codes[index]
        length = int(lengths[index])
        is_oov = bool(oov[position])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            p_one = global_p_one
            used = False
            if state_valid:
                zero = float(count_zero[state])
                one = float(count_one[state])
                total = zero + one
                if total >= 2.0:
                    p_one = (one + 0.5) / (total + 1.0)
                    used = True
            p = p_one if bit == 1 else 1.0 - p_one
            gp = global_p_one if bit == 1 else 1.0 - global_p_one
            current_loss = -math.log2(max(p, 1e-30))
            current_global = -math.log2(max(gp, 1e-30))
            loss += current_loss
            global_loss += current_global
            bits += 1
            if used:
                trie_reads += 1
            if is_oov:
                oov_loss += current_loss
                oov_global_loss += current_global
                oov_bits += 1
                if used:
                    oov_trie_reads += 1
            if state_valid:
                child = int(child_one[state] if bit == 1 else child_zero[state])
                if child >= 0:
                    state = child
                else:
                    state_valid = False
        if boundary[index]:
            state = 0
            state_valid = True
    return np.asarray(
        [loss, global_loss, oov_loss, oov_global_loss, trie_reads, oov_trie_reads, bits, oov_bits],
        dtype=np.float64,
    )


def word_oov_mask(train: np.ndarray, test: np.ndarray, boundary: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    def collect(ids: np.ndarray) -> list[tuple[int, ...]]:
        words: list[tuple[int, ...]] = []
        current: list[int] = []
        for raw in ids:
            token = int(raw)
            if boundary[token]:
                if current:
                    words.append(tuple(current))
                    current = []
            else:
                current.append(token)
        if current:
            words.append(tuple(current))
        return words

    train_words = set(collect(train))
    mask = np.zeros(len(test), dtype=np.uint8)
    test_words = 0
    oov_words = 0
    current: list[int] = []
    positions: list[int] = []
    for position, raw in enumerate(test):
        token = int(raw)
        if boundary[token]:
            if current:
                test_words += 1
                if tuple(current) not in train_words:
                    oov_words += 1
                    mask[np.asarray(positions, dtype=np.int64)] = 1
                current = []
                positions = []
        else:
            current.append(token)
            positions.append(position)
    if current:
        test_words += 1
        if tuple(current) not in train_words:
            oov_words += 1
            mask[np.asarray(positions, dtype=np.int64)] = 1
    return mask, {
        "train_word_types": len(train_words),
        "test_words": test_words,
        "oov_words": oov_words,
        "oov_word_rate": oov_words / max(test_words, 1),
        "oov_characters": int(mask.sum()),
    }


def run_arm(
    name: str,
    train: np.ndarray,
    test: np.ndarray,
    oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    boundary: np.ndarray,
) -> dict[str, Any]:
    print(f"[WPS-{name}] train trie", flush=True)
    tables = train_trie(train, codes, lengths, boundary)
    *arrays, stats = tables
    score = score_trie(test, oov, codes, lengths, boundary, *arrays, stats)
    result = {
        "arm": name,
        "trie_nodes": int(stats[0]),
        "trie_array_bytes": int(sum(array.nbytes for array in arrays)),
        "full_bpc": float(score[0] / len(test)),
        "global_bit_floor_bpc": float(score[1] / len(test)),
        "gain_over_global_bpc": float((score[1] - score[0]) / len(test)),
        "oov_bpc": float(score[2] / max(np.count_nonzero(oov), 1)),
        "oov_global_bit_floor_bpc": float(score[3] / max(np.count_nonzero(oov), 1)),
        "oov_gain_over_global_bpc": float((score[3] - score[2]) / max(np.count_nonzero(oov), 1)),
        "trie_bit_read_rate": float(score[4] / max(score[6], 1.0)),
        "oov_trie_bit_read_rate": float(score[5] / max(score[7], 1.0)),
        "mean_bits_per_character": float(score[6] / len(test)),
        "oov_mean_bits_per_character": float(score[7] / max(np.count_nonzero(oov), 1)),
        "finite": bool(np.isfinite(score).all()),
    }
    del tables, arrays, stats, score
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    train = cache["train"][:args.train_chars].astype(np.int64, copy=False)
    test = cache["val"][:args.test_chars].astype(np.int64, copy=False)
    chars = [str(value) for value in cache["chars"].tolist()]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    oov, word_audit = word_oov_mask(train, test, boundary)
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(train, minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    arms = {
        name: run_arm(name, train, test, oov, codes, lengths, boundary)
        for name, codes, lengths in (
            ("TRUE", true_codes, true_lengths),
            ("SHUFFLE", shuffle_codes, shuffle_lengths),
            ("TOKEN", token_codes, token_lengths),
        )
    }
    comparisons = {
        "shuffle_minus_true_oov_bpc": arms["SHUFFLE"]["oov_bpc"] - arms["TRUE"]["oov_bpc"],
        "token_minus_true_oov_bpc": arms["TOKEN"]["oov_bpc"] - arms["TRUE"]["oov_bpc"],
        "shuffle_minus_true_oov_read_rate": arms["TRUE"]["oov_trie_bit_read_rate"] - arms["SHUFFLE"]["oov_trie_bit_read_rate"],
        "token_minus_true_oov_read_rate": arms["TRUE"]["oov_trie_bit_read_rate"] - arms["TOKEN"]["oov_trie_bit_read_rate"],
    }
    gates = {
        "true_full_gain_ge_0_25": arms["TRUE"]["gain_over_global_bpc"] >= 0.25,
        "true_oov_gain_ge_0_25": arms["TRUE"]["oov_gain_over_global_bpc"] >= 0.25,
        "shuffle_minus_true_oov_ge_0_10": comparisons["shuffle_minus_true_oov_bpc"] >= 0.10,
        "token_minus_true_oov_ge_0_10": comparisons["token_minus_true_oov_bpc"] >= 0.10,
        "true_oov_read_rate_gt_controls": (
            comparisons["shuffle_minus_true_oov_read_rate"] > 0.0
            and comparisons["token_minus_true_oov_read_rate"] > 0.0
        ),
        "all_finite": all(row["finite"] for row in arms.values()),
        "matched_codeword_multisets": bool(
            shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]
        ),
    }
    verdict = "PASS_WORD_BIT_PATH_MODEL" if all(gates.values()) else "KILL_WORD_BIT_PATH_MODEL"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "word_audit": word_audit,
        "arms": arms,
        "comparisons": comparisons,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_BIT_PATH_SHARING_사전설계.md"),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_code_audit": shuffle_audit,
            "token_code_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "claim_boundary": "Raw bit-path information audit; not exact legal-character normalization or a complete model.",
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[WPS] true_oov={arms['TRUE']['oov_bpc']:.6f} "
        f"shuffle_gap={comparisons['shuffle_minus_true_oov_bpc']:+.6f} "
        f"token_gap={comparisons['token_minus_true_oov_bpc']:+.6f} "
        f"true_read={arms['TRUE']['oov_trie_bit_read_rate']:.3f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
