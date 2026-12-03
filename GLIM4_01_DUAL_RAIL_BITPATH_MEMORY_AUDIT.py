#!/usr/bin/env python3
"""Exact GLIM path memory plus canonical structural-address generalization rail."""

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
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as canonical
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance
import GLIM4_01_WORD_PATH_RESIDUAL_LOCAL as wordpath
import GLIM4_01_WORD_PATH_RESIDUAL_SCALE_LOCAL as wordscale


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = canonical.SEALED
PARENT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_REPLICATION_1M_50K.json"
DESIGN = ROOT / "GLIM4_01_DUAL_RAIL_BITPATH_MEMORY_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_DUAL_RAIL_BITPATH_MEMORY_1M.json"
CANONICAL_FEATURES = 1 + canonical.NEAR_FEATURES + canonical.QUERY_BITS + canonical.FAR_FEATURES
EXACT_FEATURES = 5
FULL_FEATURES = CANONICAL_FEATURES + EXACT_FEATURES
TRAIN_EXAMPLES = 200_000
TRIE_NODE_CAP = 2_500_001
SEED = 40_101_657
WEIGHTS = fixed.WEIGHTS


@njit
def clipped_logit(probability: float) -> float:
    p = min(max(probability, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


@njit
def exact_selected_features(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    boundary: np.ndarray,
    selected_positions: np.ndarray,
    selected_base_probability: np.ndarray,
    child_zero: np.ndarray,
    child_one: np.ndarray,
    count_zero: np.ndarray,
    count_one: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    output = np.zeros((len(selected_positions), EXACT_FEATURES), dtype=np.float32)
    audit = np.zeros(5, dtype=np.int64)
    state = 0
    depth = 0
    global_position = 0
    selected_cursor = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            if (
                selected_cursor < len(selected_positions)
                and global_position == int(selected_positions[selected_cursor])
            ):
                path_p, confidence = wordpath.trie_probability(state, count_zero, count_one)
                base_p = float(selected_base_probability[selected_cursor])
                output[selected_cursor, 0] = clipped_logit(path_p)
                output[selected_cursor, 1] = confidence
                output[selected_cursor, 2] = clipped_logit(path_p) - clipped_logit(base_p)
                output[selected_cursor, 3] = math.log1p(depth) / math.log(512.0)
                output[selected_cursor, 4] = 1.0 if state >= 0 else 0.0
                if confidence > 0.0:
                    audit[0] += 1
                    audit[1] += int(count_zero[state]) + int(count_one[state])
                if state >= 0:
                    audit[2] += 1
                if depth > audit[3]:
                    audit[3] = depth
                selected_cursor += 1
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if state >= 0:
                state = int(child_one[state] if bit == 1 else child_zero[state])
            depth += 1
            global_position += 1
        if boundary[index]:
            state = 0
            depth = 0
    audit[4] = selected_cursor
    return output, audit


def examples(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    signatures: np.ndarray,
    phases_by_token: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    near_columns: np.ndarray,
    boundary: np.ndarray,
    trie_arrays: list[np.ndarray],
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    bits, choices, _nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    starts, widths = fixed.character_starts(ids, lengths)
    all_positions = np.flatnonzero(choices)
    all_characters = np.searchsorted(starts, anchors[all_positions], side="left")
    keep = all_characters >= canonical.hcpi.WINDOW + 2
    all_positions = all_positions[keep]
    all_characters = all_characters[keep]
    if limit is not None and len(all_positions) > limit:
        selected = np.linspace(0, len(all_positions) - 1, limit, dtype=np.int64)
        positions = all_positions[selected]
        characters = all_characters[selected]
    else:
        positions = all_positions
        characters = all_characters
    prefix_lengths = positions - anchors[positions]
    all_base = canonical.fusion.base_choice_probabilities(bits, choices, *base_arrays, base_stats)
    all_choice_positions = np.flatnonzero(choices)
    probability = all_base[np.searchsorted(all_choice_positions, positions)]
    canonical_values, canonical_audit = canonical.labeled_address_features(
        ids, codes, lengths, signatures, starts, widths,
        characters.astype(np.int64), prefix_lengths.astype(np.int64),
    )
    near_full = canonical.aligned.aligned_history_matrix(
        ids, codes, lengths, anchors, positions, 256, 8, 49,
    )
    exact_values, exact_audit = exact_selected_features(
        ids, codes, lengths, boundary, positions, probability, *trie_arrays,
    )
    matrix = np.empty((len(positions), FULL_FEATURES), dtype=np.float32)
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    matrix[:, 0] = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    matrix[:, 1:1 + canonical.NEAR_FEATURES] = near_full[:, near_columns]
    matrix[:, 1 + canonical.NEAR_FEATURES:CANONICAL_FEATURES] = canonical_values
    matrix[:, CANONICAL_FEATURES:] = exact_values
    target_tokens = ids[characters]
    phase_ids = phases_by_token[target_tokens, prefix_lengths].astype(np.int16)
    targets = bits[positions].astype(np.uint8, copy=True)
    rows = max(len(positions), 1)
    audit = {
        "examples": int(len(positions)),
        "canonical_address_coverage": float(canonical_audit[0] / rows),
        "canonical_prefix_survival_coverage": float(canonical_audit[1] / rows),
        "exact_path_confidence_coverage": float(exact_audit[0] / rows),
        "exact_path_state_coverage": float(exact_audit[2] / rows),
        "mean_exact_support_when_active": float(exact_audit[1] / max(exact_audit[0], 1)),
        "maximum_word_path_depth_bits": int(exact_audit[3]),
        "selected_position_coverage": float(exact_audit[4] / rows),
        "active_phase_count": int(len(np.unique(phase_ids))),
    }
    del bits, choices, anchors, starts, widths, all_positions, all_characters
    del all_base, all_choice_positions, canonical_values, near_full, exact_values, target_tokens
    return matrix, phase_ids, targets, probability, audit


def exact_view(matrix: np.ndarray) -> np.ndarray:
    return np.concatenate((matrix[:, :1], matrix[:, CANONICAL_FEATURES:]), axis=1)


def run_arm(
    name: str,
    memory_train: np.ndarray,
    phase_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    near_columns: np.ndarray,
    boundary: np.ndarray,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    payloads, payload_widths = canonical.hcpi.component_parts(codes, lengths)
    signatures = canonical.coarse_signatures(payloads, payload_widths)
    phases_by_token = canonical.phase.phase_lookup(codes, lengths)
    print(f"[DRBM-{name}] train exact path rail and canonical rail", flush=True)
    tables = g713.train_tables_variable(memory_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    trie_tables = wordscale.train_trie_capped(
        memory_train, codes, lengths, boundary, TRIE_NODE_CAP,
    )
    *trie_arrays, trie_stats = trie_tables
    train_x, train_phases, train_y, _, train_audit = examples(
        phase_train, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, boundary, trie_arrays,
        TRAIN_EXAMPLES,
    )
    phases = canonical.phase.selected_phases(train_phases)
    full_models = canonical.phase.train_models(train_x, train_phases, train_y, slice(None), phases)
    canonical_models = canonical.phase.train_models(
        train_x, train_phases, train_y, slice(0, CANONICAL_FEATURES), phases,
    )
    train_exact = exact_view(train_x)
    exact_models = canonical.phase.train_models(
        train_exact, train_phases, train_y, slice(None), phases,
    )
    del train_x, train_exact, train_phases, train_y
    gc.collect()
    cal_x, cal_phases, cal_y, cal_base, cal_audit = examples(
        calibration, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, boundary, trie_arrays, None,
    )
    cal_full, cal_coverage = canonical.phase.predict_models(
        cal_x, cal_phases, cal_base, full_models, slice(None),
    )
    cal_canonical, _ = canonical.phase.predict_models(
        cal_x, cal_phases, cal_base, canonical_models, slice(0, CANONICAL_FEATURES),
    )
    cal_exact_x = exact_view(cal_x)
    cal_exact, _ = canonical.phase.predict_models(
        cal_exact_x, cal_phases, cal_base, exact_models, slice(None),
    )
    cal_full_grid = fixed.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_canonical_grid = fixed.bpc_grid(cal_y, cal_base, cal_canonical, len(calibration))
    cal_exact_grid = fixed.bpc_grid(cal_y, cal_base, cal_exact, len(calibration))
    full_index = min(range(len(WEIGHTS)), key=lambda i: (cal_full_grid[i], WEIGHTS[i]))
    canonical_index = min(range(len(WEIGHTS)), key=lambda i: (cal_canonical_grid[i], WEIGHTS[i]))
    exact_index = min(range(len(WEIGHTS)), key=lambda i: (cal_exact_grid[i], WEIGHTS[i]))
    del cal_x, cal_exact_x, cal_phases, cal_y, cal_base, cal_full, cal_canonical, cal_exact
    gc.collect()
    test_x, test_phases, test_y, test_base, test_audit = examples(
        test, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, boundary, trie_arrays, None,
    )
    test_full, test_coverage = canonical.phase.predict_models(
        test_x, test_phases, test_base, full_models, slice(None),
    )
    test_canonical, _ = canonical.phase.predict_models(
        test_x, test_phases, test_base, canonical_models, slice(0, CANONICAL_FEATURES),
    )
    test_exact_x = exact_view(test_x)
    test_exact, _ = canonical.phase.predict_models(
        test_exact_x, test_phases, test_base, exact_models, slice(None),
    )
    test_full_grid = fixed.bpc_grid(test_y, test_base, test_full, len(test))
    test_canonical_grid = fixed.bpc_grid(test_y, test_base, test_canonical, len(test))
    test_exact_grid = fixed.bpc_grid(test_y, test_base, test_exact, len(test))
    permutation = causal.node_permutation(test_phases, SEED + seed_offset)
    exact_shuffled = test_x.copy()
    exact_shuffled[:, CANONICAL_FEATURES:] = test_x[permutation, CANONICAL_FEATURES:]
    exact_shuffled_p, _ = canonical.phase.predict_models(
        exact_shuffled, test_phases, test_base, full_models, slice(None),
    )
    canonical_shuffled = test_x.copy()
    canonical_shuffled[:, 1:CANONICAL_FEATURES] = test_x[permutation, 1:CANONICAL_FEATURES]
    canonical_shuffled_p, _ = canonical.phase.predict_models(
        canonical_shuffled, test_phases, test_base, full_models, slice(None),
    )
    clean_loss = fixed.selected_loss(test_y, test_base, test_full, float(WEIGHTS[full_index]))
    exact_shuffled_loss = fixed.selected_loss(
        test_y, test_base, exact_shuffled_p, float(WEIGHTS[full_index]),
    )
    canonical_shuffled_loss = fixed.selected_loss(
        test_y, test_base, canonical_shuffled_p, float(WEIGHTS[full_index]),
    )
    choice_rate = len(test_y) / len(test)
    actual_trie_bytes = int(int(trie_stats[0]) * 16)
    result = {
        "arm": name,
        "selected_full_weight": float(WEIGHTS[full_index]),
        "selected_canonical_weight": float(WEIGHTS[canonical_index]),
        "selected_exact_weight": float(WEIGHTS[exact_index]),
        "base_bpc": float(test_full_grid[0]),
        "full_bpc": float(test_full_grid[full_index]),
        "canonical_only_bpc": float(test_canonical_grid[canonical_index]),
        "exact_only_bpc": float(test_exact_grid[exact_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "gain_over_canonical_only_bpc": float(
            test_canonical_grid[canonical_index] - test_full_grid[full_index]
        ),
        "gain_over_exact_only_bpc": float(
            test_exact_grid[exact_index] - test_full_grid[full_index]
        ),
        "exact_rail_shuffle": causal.block_ci(exact_shuffled_loss - clean_loss, choice_rate),
        "canonical_rail_shuffle": causal.block_ci(
            canonical_shuffled_loss - clean_loss, choice_rate,
        ),
        "calibration_full_bpc_by_weight": {
            str(float(weight)): float(cal_full_grid[index]) for index, weight in enumerate(WEIGHTS)
        },
        "test_full_bpc_by_weight": {
            str(float(weight)): float(test_full_grid[index]) for index, weight in enumerate(WEIGHTS)
        },
        "train_audit": train_audit,
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
        "trie": {
            "nodes": int(trie_stats[0]),
            "node_cap": int(trie_stats[4]),
            "overflow": int(trie_stats[3]),
            "actual_bytes": actual_trie_bytes,
            "allocated_bytes": int(sum(array.nbytes for array in trie_arrays)),
        },
        "trained_phase_models": len(full_models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "finite": bool(
            np.isfinite(cal_full_grid).all() and np.isfinite(cal_canonical_grid).all()
            and np.isfinite(cal_exact_grid).all() and np.isfinite(test_full_grid).all()
            and np.isfinite(test_canonical_grid).all() and np.isfinite(test_exact_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(exact_shuffled_loss).all()
            and np.isfinite(canonical_shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, trie_tables, trie_arrays, trie_stats
    del full_models, canonical_models, exact_models, test_x, test_exact_x, test_phases
    del test_y, test_base, test_full, test_canonical, test_exact
    del exact_shuffled, exact_shuffled_p, canonical_shuffled, canonical_shuffled_p
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    memory_train = all_train[:500_000]
    phase_train = all_train[500_000:1_000_000]
    calibration = all_train[1_250_000:1_262_500]
    test = all_train[1_262_500:1_312_500]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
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
    for offset, (name, codes, lengths) in enumerate((
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    )):
        arms[name] = run_arm(
            name, memory_train, phase_train, calibration, test,
            codes, lengths, grammar, near_columns, boundary, offset,
        )
    margins = {
        name: arms[name]["full_bpc"] - arms["TRUE"]["full_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_30": true["gain_over_base_bpc"] >= 0.30,
        "exact_adds_ge_0_05": true["gain_over_canonical_only_bpc"] >= 0.05,
        "canonical_adds_ge_0_05": true["gain_over_exact_only_bpc"] >= 0.05,
        "exact_shuffle_ci_positive": true["exact_rail_shuffle"]["ci95_low"] > 0.0,
        "canonical_shuffle_ci_positive": true["canonical_rail_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "trie_overflow_zero": all(row["trie"]["overflow"] == 0 for row in arms.values()),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_DUAL_RAIL_BITPATH_MEMORY_TO_SCALE"
        if all(gates.values()) else "KILL_DUAL_RAIL_BITPATH_MEMORY"
    )
    result = {
        "schema": "GLIM4_01_DUAL_RAIL_BITPATH_MEMORY_V1",
        "verdict": verdict,
        "configuration": {
            "memory_train_chars": len(memory_train),
            "phase_train_chars": len(phase_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "phase_train_examples": TRAIN_EXAMPLES,
            "base_table_bits": 23,
            "trie_node_cap": TRIE_NODE_CAP,
            "canonical_features": CANONICAL_FEATURES,
            "exact_features": EXACT_FEATURES,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "1M dual-rail audit; no scale/executable/4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_sha256": provenance.sha256_file(PARENT),
            "wordpath_source_sha256": provenance.sha256_file(Path(wordpath.__file__)),
            "cache_sha256": provenance.sha256_file(CACHE),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[DRBM] gain={true['gain_over_base_bpc']:+.6f} "
        f"exact_add={true['gain_over_canonical_only_bpc']:+.6f} "
        f"canonical_add={true['gain_over_exact_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
