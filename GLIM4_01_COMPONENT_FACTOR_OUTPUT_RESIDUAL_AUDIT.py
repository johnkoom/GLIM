#!/usr/bin/env python3
"""Open-grammar component-factor expert mixed with the sealed order64 floor."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as prefix
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_AUDIT as fusion
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DESIGN = ROOT / "GLIM4_01_COMPONENT_FACTOR_OUTPUT_RESIDUAL_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_COMPONENT_FACTOR_OUTPUT_RESIDUAL_1M.json"
SMOOTHING = 0.5
ALPHAS = np.asarray([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4], dtype=np.float64)


def component_classes(
    codes: np.ndarray, lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    payloads, widths = prefix.component_parts(codes, lengths)
    hangul = np.asarray([
        format(int(code), f"0{int(length)}b")[0] == "1"
        for code, length in zip(codes.tolist(), lengths.tolist())
    ], dtype=np.bool_)
    classes: list[np.ndarray] = []
    cardinalities: list[int] = []
    for role in range(3):
        pairs = sorted({
            (int(widths[token, role]), int(payloads[token, role]))
            for token in np.flatnonzero(hangul).tolist()
        })
        lookup = {pair: index for index, pair in enumerate(pairs)}
        values = np.full(len(codes), -1, dtype=np.int16)
        for token in np.flatnonzero(hangul).tolist():
            values[token] = lookup[(int(widths[token, role]), int(payloads[token, role]))]
        classes.append(values)
        cardinalities.append(len(pairs))
    special_tokens = np.flatnonzero(~hangul)
    special = np.full(len(codes), -1, dtype=np.int16)
    for index, token in enumerate(special_tokens.tolist()):
        special[token] = index
    audit = {
        "hangul_codewords": int(np.count_nonzero(hangul)),
        "special_codewords": int(len(special_tokens)),
        "cho_classes": cardinalities[0],
        "jung_classes": cardinalities[1],
        "jong_classes": cardinalities[2],
    }
    if cardinalities != [19, 21, 28]:
        raise RuntimeError(f"unexpected component cardinalities: {cardinalities}")
    return hangul, classes[0], classes[1], classes[2], special, audit


@njit
def train_counts(
    ids: np.ndarray,
    hangul: np.ndarray,
    cho: np.ndarray,
    jung: np.ndarray,
    jong: np.ndarray,
    special: np.ndarray,
) -> tuple:
    contexts = 22 * 29
    flag = np.zeros((2, 2), dtype=np.uint32)
    cho_counts = np.zeros((contexts, 19), dtype=np.uint32)
    jung_counts = np.zeros((contexts, 19, 21), dtype=np.uint32)
    jong_counts = np.zeros((29, 19, 21, 28), dtype=np.uint32)
    special_counts = np.zeros((2, 13), dtype=np.uint32)
    updates = 0
    for position in range(1, len(ids)):
        previous = int(ids[position - 1])
        target = int(ids[position])
        previous_flag = 1 if hangul[previous] else 0
        target_flag = 1 if hangul[target] else 0
        flag[previous_flag, target_flag] += 1
        if previous_flag == 1:
            previous_jung = int(jung[previous])
            previous_jong = int(jong[previous])
        else:
            previous_jung = 21
            previous_jong = 28
        context = previous_jung * 29 + previous_jong
        if target_flag == 1:
            target_cho = int(cho[target])
            target_jung = int(jung[target])
            target_jong = int(jong[target])
            cho_counts[context, target_cho] += 1
            jung_counts[context, target_cho, target_jung] += 1
            jong_counts[previous_jong, target_cho, target_jung, target_jong] += 1
        else:
            special_counts[previous_flag, int(special[target])] += 1
        updates += 1
    return flag, cho_counts, jung_counts, jong_counts, special_counts, updates


@njit
def target_probabilities(
    ids: np.ndarray,
    hangul: np.ndarray,
    cho: np.ndarray,
    jung: np.ndarray,
    jong: np.ndarray,
    special: np.ndarray,
    flag: np.ndarray,
    cho_counts: np.ndarray,
    jung_counts: np.ndarray,
    jong_counts: np.ndarray,
    special_counts: np.ndarray,
    smoothing: float,
) -> np.ndarray:
    output = np.ones(len(ids), dtype=np.float64)
    for position in range(1, len(ids)):
        previous = int(ids[position - 1])
        target = int(ids[position])
        previous_flag = 1 if hangul[previous] else 0
        target_flag = 1 if hangul[target] else 0
        flag_total = float(flag[previous_flag].sum())
        probability = (float(flag[previous_flag, target_flag]) + smoothing) / (
            flag_total + 2.0 * smoothing
        )
        if previous_flag == 1:
            previous_jung = int(jung[previous])
            previous_jong = int(jong[previous])
        else:
            previous_jung = 21
            previous_jong = 28
        context = previous_jung * 29 + previous_jong
        if target_flag == 1:
            target_cho = int(cho[target])
            target_jung = int(jung[target])
            target_jong = int(jong[target])
            probability *= (
                float(cho_counts[context, target_cho]) + smoothing
            ) / (float(cho_counts[context].sum()) + 19.0 * smoothing)
            probability *= (
                float(jung_counts[context, target_cho, target_jung]) + smoothing
            ) / (float(jung_counts[context, target_cho].sum()) + 21.0 * smoothing)
            probability *= (
                float(jong_counts[previous_jong, target_cho, target_jung, target_jong]) + smoothing
            ) / (
                float(jong_counts[previous_jong, target_cho, target_jung].sum())
                + 28.0 * smoothing
            )
        else:
            probability *= (
                float(special_counts[previous_flag, int(special[target])]) + smoothing
            ) / (float(special_counts[previous_flag].sum()) + 13.0 * smoothing)
        output[position] = probability
    return output


def base_character_probabilities(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
) -> np.ndarray:
    bits, choices, _nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    positions = np.flatnonzero(choices)
    probability_one = fusion.base_choice_probabilities(bits, choices, *base_arrays, base_stats)
    target_probability = np.where(
        bits[positions] == 1, probability_one, 1.0 - probability_one,
    )
    starts, _widths = fixed.character_starts(ids, lengths)
    character_indices = np.searchsorted(starts, anchors[positions], side="left")
    log_probability = np.zeros(len(ids), dtype=np.float64)
    np.add.at(log_probability, character_indices, np.log(np.clip(target_probability, 1e-30, 1.0)))
    result = np.exp(log_probability)
    del bits, choices, anchors, positions, probability_one, target_probability
    return result


def bpc_grid(base_probability: np.ndarray, factor_probability: np.ndarray) -> np.ndarray:
    base_values = base_probability[1:]
    factor_values = factor_probability[1:]
    return np.asarray([
        -np.log2(np.clip(
            (1.0 - alpha) * base_values + alpha * factor_values, 1e-30, 1.0,
        )).sum() / len(base_probability)
        for alpha in ALPHAS
    ], dtype=np.float64)


def run_arm(
    name: str,
    base_train: np.ndarray,
    factor_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
) -> dict[str, Any]:
    started = time.perf_counter()
    hangul, cho, jung, jong, special, class_audit = component_classes(codes, lengths)
    print(f"[CFOR-{name}] component-factor open grammar", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    counts = train_counts(factor_train, hangul, cho, jung, jong, special)
    *count_arrays, updates = counts
    count_bytes = sum(array.nbytes for array in count_arrays)
    cal_base = base_character_probabilities(
        calibration, codes, lengths, grammar, base_arrays, base_stats,
    )
    cal_factor = target_probabilities(
        calibration, hangul, cho, jung, jong, special, *count_arrays, SMOOTHING,
    )
    cal_grid = bpc_grid(cal_base, cal_factor)
    selected_index = min(range(len(ALPHAS)), key=lambda i: (cal_grid[i], ALPHAS[i]))
    test_base = base_character_probabilities(
        test, codes, lengths, grammar, base_arrays, base_stats,
    )
    test_factor = target_probabilities(
        test, hangul, cho, jung, jong, special, *count_arrays, SMOOTHING,
    )
    test_grid = bpc_grid(test_base, test_factor)
    result = {
        "arm": name,
        "selected_alpha": float(ALPHAS[selected_index]),
        "base_character_bpc": float(test_grid[0]),
        "factor_only_character_bpc": float(-np.log2(np.clip(test_factor[1:], 1e-30, 1.0)).sum() / len(test)),
        "combined_character_bpc": float(test_grid[selected_index]),
        "gain_over_base_bpc": float(test_grid[0] - test_grid[selected_index]),
        "calibration_bpc_by_alpha": {
            str(float(alpha)): float(cal_grid[index])
            for index, alpha in enumerate(ALPHAS)
        },
        "test_bpc_by_alpha": {
            str(float(alpha)): float(test_grid[index])
            for index, alpha in enumerate(ALPHAS)
        },
        "component_classes": class_audit,
        "factor_updates": int(updates),
        "count_bytes": int(count_bytes),
        "factor_probability_min": float(test_factor[1:].min()),
        "factor_probability_max": float(test_factor[1:].max()),
        "finite": bool(
            np.isfinite(cal_grid).all() and np.isfinite(test_grid).all()
            and np.isfinite(test_factor).all() and np.all(test_factor > 0.0)
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, counts, count_arrays
    del cal_base, cal_factor, test_base, test_factor
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:500_000]
    factor_train = all_train[500_000:1_000_000]
    calibration = all_val[:12_500]
    test = all_val[12_500:25_000]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[:1_000_000], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED + 1, False,
    )
    grammar = base.LegalGrammar([char for char in chars if not g712.is_hangul(char)])
    arms: dict[str, Any] = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        arms[name] = run_arm(
            name, base_train, factor_train, calibration, test,
            codes, lengths, grammar,
        )
    margins = {
        name: arms[name]["combined_character_bpc"] - arms["TRUE"]["combined_character_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "true_alpha_positive": true["selected_alpha"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "count_memory_le_16MiB": max(row["count_bytes"] for row in arms.values()) <= 16 * 1024 * 1024,
        "component_cardinality_exact": all(
            list(row["component_classes"].values())[2:] == [19, 21, 28]
            for row in arms.values()
        ),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_COMPONENT_FACTOR_OUTPUT_TO_LONG_CONTEXT"
        if all(gates.values()) else "KILL_COMPONENT_FACTOR_OUTPUT_RESIDUAL"
    )
    result = {
        "schema": "GLIM4_01_COMPONENT_FACTOR_OUTPUT_RESIDUAL_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "factor_train_chars": len(factor_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "smoothing": SMOOTHING,
            "alphas": ALPHAS.tolist(),
            "normalization": "open 19x21x28 Hangul plus 13 specials",
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "component-output capacity diagnostic; long-range address not yet attached",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(CACHE),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[CFOR] gain={true['gain_over_base_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f} "
        f"factor={true['factor_only_character_bpc']:.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
