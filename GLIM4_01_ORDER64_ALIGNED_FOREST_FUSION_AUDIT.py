#!/usr/bin/env python3
"""Complementarity audit between sealed aligned Boolean forest and order64."""

from __future__ import annotations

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
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SCALE_1M.json"
DESIGN = ROOT / "GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_1M.json"
WEIGHTS = np.asarray([0.0, 0.0625, 0.125, 0.25, 0.5, 1.0], dtype=np.float64)


def runtime_model(serialized: dict[str, Any], minimum_support: int) -> dict[str, Any]:
    trees = {}
    for raw in serialized["trees"]:
        row = dict(raw)
        node = int(row.pop("grammar_node"))
        trees[node] = row
    node_counts = {
        int(row["grammar_node"]): [int(row["zero"]), int(row["one"])]
        for row in serialized["node_counts"]
    }
    leaf_counts = {
        (int(row["grammar_node"]), int(row["leaf"])): [int(row["zero"]), int(row["one"])]
        for row in serialized["leaf_counts"]
    }
    return {
        "trees": trees,
        "calibration": {
            "node": node_counts,
            "leaf": leaf_counts,
            "global": [int(value) for value in serialized["global_counts"]],
        },
        "minimum_support": minimum_support,
    }


@njit
def base_choice_probabilities(
    bits: np.ndarray,
    choices: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> np.ndarray:
    result = np.empty(int(np.count_nonzero(choices)), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    for index in range(len(bits)):
        if choices[index]:
            result[cursor] = g714.probability_one(
                rolling, bits_seen, keys, used, long_zero, long_one,
                short_zero, short_one, stats,
            )
            cursor += 1
        rolling = (rolling << np.uint64(1)) | np.uint64(bits[index])
        bits_seen += 1
    return result


def split_probabilities(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    model: dict[str, Any],
    model_config: dict[str, Any],
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bits, choices, nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    positions = np.flatnonzero(choices).astype(np.int64)
    matrix = aligned.aligned_history_matrix(
        ids, codes, lengths, anchors, positions,
        int(model_config["history_width"]), int(model_config["max_back"]),
        int(model_config["slot_bits"]),
    )
    forest_probability, _node_probability, _coverage = forest.predict_forest(
        matrix, nodes[positions], model["trees"], model["calibration"],
        model["minimum_support"],
    )
    base_probability = base_choice_probabilities(
        bits, choices, *base_arrays, base_stats,
    )
    targets = bits[positions]
    return targets, base_probability, forest_probability


def grid_losses(
    targets: np.ndarray,
    base_probability: np.ndarray,
    forest_probability: np.ndarray,
    characters: int,
) -> np.ndarray:
    losses = np.empty(len(WEIGHTS), dtype=np.float64)
    for index, weight in enumerate(WEIGHTS):
        probability = (1.0 - weight) * base_probability + weight * forest_probability
        selected = np.where(targets == 1, probability, 1.0 - probability)
        losses[index] = float(-np.log2(np.clip(selected, 1e-30, 1.0)).sum() / characters)
    return losses


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    serialized_model: dict[str, Any],
    model_config: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    model = runtime_model(serialized_model, int(model_config["minimum_calibration_support"]))
    print(f"[O64F-{name}] train order64 base", flush=True)
    tables = g713.train_tables_variable(train, codes, lengths, 24)
    *base_arrays, base_stats = tables
    print(f"[O64F-{name}] calibration fusion", flush=True)
    cal = split_probabilities(
        calibration, codes, lengths, grammar, model, model_config, base_arrays, base_stats,
    )
    calibration_losses = grid_losses(*cal, len(calibration))
    selected_index = min(
        range(len(WEIGHTS)), key=lambda index: (calibration_losses[index], WEIGHTS[index]),
    )
    print(f"[O64F-{name}] independent test", flush=True)
    tested = split_probabilities(
        test, codes, lengths, grammar, model, model_config, base_arrays, base_stats,
    )
    test_losses = grid_losses(*tested, len(test))
    result = {
        "arm": name,
        "selected_forest_weight": float(WEIGHTS[selected_index]),
        "calibration_bpc_by_weight": {
            str(float(weight)): float(calibration_losses[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "test_bpc_by_weight": {
            str(float(weight)): float(test_losses[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "base_choice_bpc": float(test_losses[0]),
        "fused_choice_bpc": float(test_losses[selected_index]),
        "gain_over_base_bpc": float(test_losses[0] - test_losses[selected_index]),
        "choice_count": int(len(tested[0])),
        "choice_bits_per_character": float(len(tested[0]) / len(test)),
        "finite": bool(np.isfinite(calibration_losses).all() and np.isfinite(test_losses).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, model, cal, tested
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    model_config = sealed["config"]
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    train = all_train[:1_000_000]
    calibration = all_val[:12_500]
    test = all_val[12_500:25_000]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(train, minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True,
    )
    specials = [character for character in chars if not g712.is_hangul(character)]
    grammar = base.LegalGrammar(specials)
    arms = {
        "TRUE": run_arm(
            "TRUE", train, calibration, test, true_codes, true_lengths, grammar,
            sealed["arms"]["TRUE"]["model"], model_config,
        ),
        "SHUFFLE": run_arm(
            "SHUFFLE", train, calibration, test, shuffle_codes, shuffle_lengths, grammar,
            sealed["arms"]["SHUFFLE"]["model"], model_config,
        ),
    }
    margin = arms["SHUFFLE"]["fused_choice_bpc"] - arms["TRUE"]["fused_choice_bpc"]
    gates = {
        "true_gain_ge_0_01": arms["TRUE"]["gain_over_base_bpc"] >= 0.01,
        "true_weight_positive": arms["TRUE"]["selected_forest_weight"] > 0.0,
        "shuffle_worse_than_true": margin > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_ORDER64_RESIDUAL_FOREST_DIRECTION" if all(gates.values()) else "KILL_ORDER64_ALIGNED_FOREST_FUSION"
    result = {
        "schema": "GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_V1",
        "verdict": verdict,
        "configuration": {
            "train_chars": len(train), "calibration_chars": len(calibration),
            "test_chars": len(test), "base_table_bits": 24,
            "weights": WEIGHTS.tolist(), "sealed_source": str(SEALED),
        },
        "arms": arms,
        "shuffle_minus_true_bpc": margin,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "sealed_sha256": provenance.sha256_file(SEALED),
            "cache_sha256": provenance.sha256_file(CACHE),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[O64F] gain={arms['TRUE']['gain_over_base_bpc']:+.6f} "
        f"shuffle={margin:+.6f} verdict={verdict}", flush=True,
    )


if __name__ == "__main__":
    main()
