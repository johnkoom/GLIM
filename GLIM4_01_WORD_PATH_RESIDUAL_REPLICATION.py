#!/usr/bin/env python3
"""Frozen independent-slice replication of the 1M word-path residual gate."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_WORD_BIT_PATH_LENGTH_MATCHED_AUDIT as matched
import GLIM4_01_WORD_BIT_PATH_SHARING_AUDIT as path_audit
import GLIM4_01_WORD_PATH_RESIDUAL_LOCAL as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
OUTPUT = ROOT / "GLIM4_01_WORD_PATH_RESIDUAL_1M_REPLICATION.json"
TRAIN_CHARS = 1_000_000
CALIBRATION_CHARS = 100_000
TEST_OFFSET = 25_000
TEST_CHARS = 25_000
SAMPLE_POSITIONS = 512


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    cache = np.load(CACHE, allow_pickle=True)
    all_train = cache["train"].astype(np.int64, copy=False)
    all_val = cache["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in cache["chars"].tolist()]
    train = all_train[:TRAIN_CHARS]
    calibration = all_train[TRAIN_CHARS:TRAIN_CHARS + CALIBRATION_CHARS]
    test = all_val[TEST_OFFSET:TEST_OFFSET + TEST_CHARS]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    oov, word_audit = path_audit.word_oov_mask(train, test, boundary)
    selected = np.unique(np.linspace(1, len(test) - 1, SAMPLE_POSITIONS, dtype=np.int64))
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    control_codes, control_lengths, control_audit = matched.length_matched_permutation(
        true_codes, true_lengths, chars, parent.SEED,
    )
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, terminals = g714.build_trie(legal_codes, legal_lengths)
    legal = (legal_codes, legal_lengths, parents, edge_bits, depths, terminals)
    arms = {
        "TRUE": parent.run_arm(
            "TRUE", train, calibration, test, oov, true_codes, true_lengths,
            boundary, legal, selected,
        ),
        "LENGTH_MATCHED": parent.run_arm(
            "LENGTH_MATCHED", train, calibration, test, oov, control_codes, control_lengths,
            boundary, legal, selected,
        ),
    }
    comparison = {
        "matched_minus_true_combined_bpc": (
            arms["LENGTH_MATCHED"]["combined_projected_bpc"]
            - arms["TRUE"]["combined_projected_bpc"]
        ),
        "matched_minus_true_combined_oov_bpc": (
            arms["LENGTH_MATCHED"]["combined_oov_projected_bpc"]
            - arms["TRUE"]["combined_oov_projected_bpc"]
        ),
    }
    gates = {
        "true_gain_ge_0_10": arms["TRUE"]["gain_over_base_projected_bpc"] >= 0.10,
        "true_oov_gain_ge_0_10": arms["TRUE"]["oov_gain_over_base_projected_bpc"] >= 0.10,
        "ownership_ge_0_10": comparison["matched_minus_true_combined_bpc"] >= 0.10,
        "oov_ownership_ge_0_10": comparison["matched_minus_true_combined_oov_bpc"] >= 0.10,
        "normalization_errors_le_1e_9": max(
            row["base_normalization_error_max"] for row in arms.values()
        ) <= 1e-9 and max(
            row["combined_normalization_error_max"] for row in arms.values()
        ) <= 1e-9,
        "matched_lengths_identical": bool(control_audit["per_character_lengths_identical"]),
        "matched_pair_multiset_equal": bool(control_audit["pair_multiset_equal"]),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_WORD_PATH_RESIDUAL_REPLICATION" if all(gates.values()) else "FAIL_WORD_PATH_RESIDUAL_REPLICATION"
    result = {
        "schema": "GLIM4_01_WORD_PATH_RESIDUAL_REPLICATION_V1",
        "verdict": verdict,
        "frozen_contract": {
            "train_chars": TRAIN_CHARS,
            "calibration_chars": CALIBRATION_CHARS,
            "test_offset": TEST_OFFSET,
            "test_chars": TEST_CHARS,
            "sample_positions": SAMPLE_POSITIONS,
            "table_bits": parent.TABLE_BITS,
            "trie_k": parent.TRIE_K,
            "alpha_grid": parent.ALPHA_GRID,
            "parent_seed": parent.SEED,
        },
        "word_audit": word_audit,
        "legal_audit": legal_audit,
        "arms": arms,
        "comparison": comparison,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "parent_code_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_PATH_RESIDUAL_LOCAL.py"),
            "cache_sha256": provenance.sha256_file(CACHE),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "sample_positions_sha256": provenance.array_sha256(selected),
            "true_code_audit": true_audit,
            "matched_audit": control_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[WPR-REPL] gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"ownership={comparison['matched_minus_true_combined_bpc']:+.6f} "
        f"oov_ownership={comparison['matched_minus_true_combined_oov_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
