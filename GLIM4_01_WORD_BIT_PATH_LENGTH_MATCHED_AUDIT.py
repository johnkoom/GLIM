#!/usr/bin/env python3
"""Length-matched ownership audit for GLIM word bit-path sharing."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_WORD_BIT_PATH_SHARING_AUDIT as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_WORD_BIT_PATH_LENGTH_MATCHED_100K.json"
SCHEMA = "GLIM4_01_WORD_BIT_PATH_LENGTH_MATCHED_V1"
SEED = 40_101_605


def length_matched_permutation(
    codes: np.ndarray, lengths: np.ndarray, chars: list[str], seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    result_codes = codes.copy()
    result_lengths = lengths.copy()
    rng = np.random.default_rng(seed)
    active = np.asarray(
        [index for index, char in enumerate(chars) if g712.is_hangul(char)], dtype=np.int64,
    )
    moved = 0
    groups = 0
    for length in np.unique(lengths[active]):
        group = active[lengths[active] == length].copy()
        if len(group) < 2:
            continue
        groups += 1
        rng.shuffle(group)
        donor = np.roll(group, 1)
        result_codes[group] = codes[donor]
        moved += len(group)
    return result_codes, result_lengths, {
        "groups": groups,
        "moved_rate": moved / len(active),
        "per_character_lengths_identical": bool(np.array_equal(result_lengths, lengths)),
        "pair_multiset_equal": bool(
            g713.pair_multiset_sha256(result_codes, result_lengths)
            == g713.pair_multiset_sha256(codes, lengths)
        ),
        "codes_sha256": provenance.array_sha256(result_codes),
        "lengths_sha256": provenance.array_sha256(result_lengths),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=parent.DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    train = cache["train"][:args.train_chars].astype(np.int64, copy=False)
    test = cache["val"][:args.test_chars].astype(np.int64, copy=False)
    chars = [str(value) for value in cache["chars"].tolist()]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    oov, word_audit = parent.word_oov_mask(train, test, boundary)
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    matched_codes, matched_lengths, matched_audit = length_matched_permutation(
        true_codes, true_lengths, chars, SEED,
    )
    arms = {
        "TRUE": parent.run_arm(
            "TRUE", train, test, oov, true_codes, true_lengths, boundary,
        ),
        "LENGTH_MATCHED": parent.run_arm(
            "LENGTH_MATCHED", train, test, oov, matched_codes, matched_lengths, boundary,
        ),
    }
    comparison = {
        "matched_minus_true_full_bpc": arms["LENGTH_MATCHED"]["full_bpc"] - arms["TRUE"]["full_bpc"],
        "matched_minus_true_oov_bpc": arms["LENGTH_MATCHED"]["oov_bpc"] - arms["TRUE"]["oov_bpc"],
        "true_minus_matched_full_read_rate": arms["TRUE"]["trie_bit_read_rate"] - arms["LENGTH_MATCHED"]["trie_bit_read_rate"],
        "true_minus_matched_oov_read_rate": arms["TRUE"]["oov_trie_bit_read_rate"] - arms["LENGTH_MATCHED"]["oov_trie_bit_read_rate"],
        "mean_bits_per_character_error": abs(
            arms["TRUE"]["mean_bits_per_character"] - arms["LENGTH_MATCHED"]["mean_bits_per_character"]
        ),
        "oov_mean_bits_per_character_error": abs(
            arms["TRUE"]["oov_mean_bits_per_character"] - arms["LENGTH_MATCHED"]["oov_mean_bits_per_character"]
        ),
    }
    gates = {
        "matched_minus_true_oov_ge_0_10": comparison["matched_minus_true_oov_bpc"] >= 0.10,
        "true_oov_read_rate_higher": comparison["true_minus_matched_oov_read_rate"] > 0.0,
        "mean_bits_per_character_identical": comparison["mean_bits_per_character_error"] == 0.0,
        "oov_mean_bits_per_character_identical": comparison["oov_mean_bits_per_character_error"] == 0.0,
        "per_character_lengths_identical": bool(matched_audit["per_character_lengths_identical"]),
        "pair_multiset_equal": bool(matched_audit["pair_multiset_equal"]),
        "moved_rate_ge_0_95": matched_audit["moved_rate"] >= 0.95,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_LENGTH_MATCHED_WORD_PATH_SIGNAL" if all(gates.values()) else "KILL_WORD_BIT_PATH_LENGTH_ARTIFACT"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "word_audit": word_audit,
        "arms": arms,
        "comparison": comparison,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "parent_code_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_BIT_PATH_SHARING_AUDIT.py"),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "matched_audit": matched_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[WPS-LM] oov_gap={comparison['matched_minus_true_oov_bpc']:+.6f} "
        f"oov_read_gap={comparison['true_minus_matched_oov_read_rate']:+.6f} "
        f"length_error={comparison['oov_mean_bits_per_character_error']:.12f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
