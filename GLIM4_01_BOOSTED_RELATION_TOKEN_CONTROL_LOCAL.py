#!/usr/bin/env python3
"""GLIM4-01: matched global-code permutation control for the boosted model."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BOOSTED_RELATION_LAWS_LOCAL as boosted
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_ISOLATED_RELATION_RESIDUAL_LOCAL as isolated
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_BOOSTED_RELATION_TOKEN_CONTROL_100K.json"
MATCHED_TRUE_BY_TRAIN_CHARS = {
    25_000: ROOT / "GLIM4_01_BOOSTED_RELATION_LAWS_SCALE_25K.json",
    100_000: ROOT / "GLIM4_01_BOOSTED_RELATION_LAWS_SMALL.json",
    400_000: ROOT / "GLIM4_01_BOOSTED_RELATION_LAWS_SCALE_400K.json",
    1_000_000: ROOT / "GLIM4_01_BOOSTED_RELATION_LAWS_SCALE_1M.json",
}
SCHEMA = "GLIM4_01_BOOSTED_RELATION_TOKEN_CONTROL_V1"
TOKEN_SEED = forest.SEED + 200
OWNERSHIP_MARGIN_BPC = 0.15
MATCHED_FIELDS = (
    "train_chars", "calibration_chars", "test_chars",
    "history_width", "max_back", "slot_bits",
    "train_examples", "calibration_examples", "test_examples",
    "candidate_features", "max_depth", "minimum_node_examples",
    "minimum_leaf", "minimum_gain", "minimum_calibration_support",
    "base_weight_fit_fraction", "residual_minimum_gain",
    "residual_regularization", "maximum_leaf_value",
)


def install_boosted_contract() -> None:
    isolated.SEED = boosted.SEED
    isolated.build_relation_trees = boosted.build_boosted_relation_trees
    isolated.relation_evidence = boosted.boosted_relation_evidence
    isolated.serializable_relation_trees = boosted.serializable_boosted_trees
    isolated.query_probability = boosted.boosted_query_probability


def main() -> None:
    isolated.DEFAULT_OUTPUT = DEFAULT_OUTPUT
    args = isolated.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    matched_true = MATCHED_TRUE_BY_TRAIN_CHARS.get(args.train_chars)
    if matched_true is None:
        raise ValueError(f"no preregistered matched TRUE result for {args.train_chars=}")
    if not matched_true.exists():
        raise FileNotFoundError(matched_true)

    matched = json.loads(matched_true.read_text(encoding="utf-8"))
    expected_code_sha = base.sha256_file(ROOT / "GLIM4_01_BOOSTED_RELATION_LAWS_LOCAL.py")
    if matched["provenance"]["code_sha256"] != expected_code_sha:
        raise RuntimeError("matched TRUE code SHA does not match current boosted implementation")
    mismatches = {
        field: {"matched": matched["config"].get(field), "current": getattr(args, field)}
        for field in MATCHED_FIELDS
        if matched["config"].get(field) != getattr(args, field)
    }
    if mismatches:
        raise RuntimeError(f"matched TRUE configuration mismatch: {mismatches}")

    install_boosted_contract()
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    all_train = cache["train"].astype(np.int64, copy=False)
    all_val = cache["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in cache["chars"].tolist()]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[: args.word_audit_chars], minlength=len(chars))
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, TOKEN_SEED, False
    )
    if not token_audit["pair_multiset_equal"] or token_audit["moved_rate"] != 1.0:
        raise RuntimeError(f"invalid TOKEN control: {token_audit}")

    grammar = base.LegalGrammar(
        [character for character in chars if not g712.is_hangul(character)]
    )
    train_ids = all_train[: args.train_chars]
    calibration_ids = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test_ids = all_val[: args.test_chars]
    words = base.extract_words(all_train[: args.word_audit_chars], chars)
    word_audit = base.word_state_audit(
        words, token_codes, token_lengths, args.history_width, args.word_types
    )
    raw_descriptors = aligned.feature_descriptors(args.max_back, args.slot_bits)
    relation_descriptors = isolated.relation_descriptors(args.max_back, args.slot_bits)
    columns = composer.lane_columns(raw_descriptors)
    token_metrics, _ = isolated.fit_arm(
        "TOKEN", train_ids, calibration_ids, test_ids,
        token_codes, token_lengths, grammar,
        raw_descriptors, relation_descriptors, columns, args,
    )

    true_bpc = float(matched["arms"]["TRUE"]["estimated_character_bpc"])
    token_bpc = float(token_metrics["estimated_character_bpc"])
    margin = token_bpc - true_bpc
    gates = {
        "matched_code_sha": matched["provenance"]["code_sha256"] == expected_code_sha,
        "matched_configuration": not mismatches,
        "control_pair_multiset_equal": bool(token_audit["pair_multiset_equal"]),
        "control_all_hangul_moved": token_audit["moved_rate"] == 1.0,
        "token_exact_word_collision_zero": word_audit["exact_signature_collisions"] == 0,
        "token_model_word_collision_zero": word_audit["model_state_collisions"] == 0,
        "finite_bpc": math.isfinite(token_bpc),
        "token_minus_true_ge_0_15": margin >= OWNERSHIP_MARGIN_BPC,
    }
    if margin >= OWNERSHIP_MARGIN_BPC and all(gates.values()):
        verdict = "PASS_GLIM4_01_STRONG_CODE_PLACEMENT_OWNERSHIP"
    elif margin > 0.0:
        verdict = "HOLD_GLIM4_01_WEAK_CODE_PLACEMENT_OWNERSHIP"
    else:
        verdict = "KILL_GLIM4_01_CODE_PLACEMENT_OWNERSHIP"

    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "contract": {
            "control": "global Hangul reassignment of the exact GLIM (code,length) multiset",
            "frequency_binned": False,
            "ownership_margin_bpc": OWNERSHIP_MARGIN_BPC,
            "model_and_learner_changed": False,
            "glim4_number": "01",
        },
        "config": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "token_seed": TOKEN_SEED,
        },
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "boosted_code_sha256": expected_code_sha,
            "matched_true_result": str(matched_true),
            "matched_true_result_sha256": base.sha256_file(matched_true),
            "cache_sha256": base.sha256_file(args.cache),
            "train_ids_sha256": base.array_sha256(train_ids),
            "calibration_ids_sha256": base.array_sha256(calibration_ids),
            "test_ids_sha256": base.array_sha256(test_ids),
            "true_code_audit": true_audit,
            "token_code_audit": token_audit,
            "legal_grammar_audit": grammar.audit,
        },
        "matched_true_character_bpc": true_bpc,
        "token_character_bpc": token_bpc,
        "token_minus_true_character_bpc": margin,
        "token_word_state_audit": word_audit,
        "token_arm": token_metrics,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[TOKEN] true={true_bpc:.6f} token={token_bpc:.6f} "
        f"margin={margin:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
