#!/usr/bin/env python3
"""Standard SHUFFLE/TOKEN audit for the GLIM word-path joint residual."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_WORD_BIT_PATH_SHARING_AUDIT as path_audit
import GLIM4_01_WORD_PATH_JOINT_LOGIT_LOCAL as joint
import GLIM4_01_WORD_PATH_RESIDUAL_LOCAL as parent
import GLIM4_01_WORD_PATH_RESIDUAL_SCALE_LOCAL as scale
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
MAX_TRIE_BYTES = 512 * 1024 * 1024
SEED = g713.SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--table-bits", type=int, required=True)
    parser.add_argument("--calibration-chars", type=int, default=100_000)
    parser.add_argument("--test-chars", type=int, default=200_000)
    parser.add_argument("--calibration-positions", type=int, default=512)
    parser.add_argument("--test-positions", type=int, default=1_024)
    parser.add_argument("--node-cap-per-train-char", type=int, default=scale.NODE_CAP_PER_TRAIN_CHAR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    all_train = np.asarray(cache["train"])
    validation = np.asarray(cache["val"])
    chars = [str(value) for value in cache["chars"].tolist()]
    if args.train_chars > len(all_train) or args.calibration_chars + args.test_chars > len(validation):
        raise ValueError("requested split exceeds cache")
    train = all_train[:args.train_chars]
    calibration = validation[:args.calibration_chars]
    test = validation[args.calibration_chars:args.calibration_chars + args.test_chars]
    frequency = np.bincount(train.astype(np.int64), minlength=len(chars))
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    test_oov, word_audit = path_audit.word_oov_mask(train, test, boundary)
    calibration_positions = np.unique(np.linspace(
        1, len(calibration) - 1, args.calibration_positions, dtype=np.int64,
    ))
    test_positions = np.unique(np.linspace(
        1, len(test) - 1, args.test_positions, dtype=np.int64,
    ))
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    if not shuffle_audit["pair_multiset_equal"] or not token_audit["pair_multiset_equal"]:
        raise RuntimeError("control changed codeword pair multiset")
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, terminals = g714.build_trie(legal_codes, legal_lengths)
    legal = (legal_codes, legal_lengths, parents, edge_bits, depths, terminals)
    node_cap = args.node_cap_per_train_char * args.train_chars + 1
    arms = {
        "TRUE": joint.run_arm(
            "TRUE", train, calibration, test, test_oov, true_codes, true_lengths,
            boundary, legal, calibration_positions, test_positions, args.table_bits, node_cap,
        ),
        "SHUFFLE": joint.run_arm(
            "SHUFFLE", train, calibration, test, test_oov, shuffle_codes, shuffle_lengths,
            boundary, legal, calibration_positions, test_positions, args.table_bits, node_cap,
        ),
        "TOKEN": joint.run_arm(
            "TOKEN", train, calibration, test, test_oov, token_codes, token_lengths,
            boundary, legal, calibration_positions, test_positions, args.table_bits, node_cap,
        ),
    }
    margins = {
        name: arms[name]["combined_projected_bpc"] - arms["TRUE"]["combined_projected_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    oov_margins = {
        name: arms[name]["combined_oov_projected_bpc"] - arms["TRUE"]["combined_oov_projected_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    enough_oov = arms["TRUE"]["oov_sample_count"] >= 64
    allocated_bytes = {row["word_path_allocated_bytes"] for row in arms.values()}
    gates = {
        "true_gain_ge_0_10": arms["TRUE"]["gain_over_base_projected_bpc"] >= 0.10,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "oov_margins_if_enough_samples": (
            not enough_oov or min(oov_margins.values()) >= 0.10
        ),
        "normalization_error_le_1e_9": max(
            row["normalization_error_max"] for row in arms.values()
        ) <= 1e-9,
        "word_path_overflow_zero": all(row["word_path_overflow"] == 0 for row in arms.values()),
        "all_actual_tries_le_512MiB": all(row["word_path_actual_bytes"] <= MAX_TRIE_BYTES for row in arms.values()),
        "allocated_trie_bytes_identical": len(allocated_bytes) == 1,
        "hash_load_lt_0_85": all(row["hash_load"] < 0.85 for row in arms.values()),
        "hash_drop_rate_lt_0_10": all(row["hash_drop_rate"] < 0.10 for row in arms.values()),
        "control_pair_multisets_equal": bool(
            shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]
        ),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_WORD_PATH_JOINT_STANDARD_CONTROLS_NEXT_SCALE" if all(gates.values()) else "FAIL_WORD_PATH_JOINT_STANDARD_CONTROLS"
    result = {
        "schema": "GLIM4_01_WORD_PATH_JOINT_CONTROL_AUDIT_V1",
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "alpha_grid": joint.ALPHAS.tolist(), "node_cap": node_cap,
        },
        "word_audit": word_audit,
        "legal_audit": legal_audit,
        "arms": arms,
        "margins": margins,
        "oov_margins": oov_margins,
        "oov_gate_active": enough_oov,
        "gates": gates,
        "claim_boundary": {
            "length_matched_10m_result": str(ROOT / "GLIM4_01_WORD_PATH_JOINT_LOGIT_10M.json"),
            "length_matched_margin": 0.0519265776513351,
            "length_matched_gate_passed": False,
        },
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_PATH_JOINT_CONTROL_AUDIT_사전설계.md"),
            "joint_code_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_PATH_JOINT_LOGIT_LOCAL.py"),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[WPJC] train={args.train_chars:,} gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
