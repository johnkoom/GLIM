#!/usr/bin/env python3
"""GLIM4-01C2: grammar-node conditioned raw-bit decision forest."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BITFLOW_RULE_LEARNING_GATE as g401a
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_SMALL.json"
SCHEMA = "GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_V1"
SEED = 40_101_402


def history_matrix(
    bits: np.ndarray,
    anchors: np.ndarray,
    positions: np.ndarray,
    width: int,
) -> np.ndarray:
    matrix = np.empty((len(positions), width), dtype=np.uint8)
    origin = anchors[positions]
    for offset in range(width):
        matrix[:, offset] = bits[origin - (offset + 1)]
    return matrix


def impurity(zero: int, one: int) -> float:
    total = zero + one
    return 0.0 if total == 0 else (2.0 * zero * one) / total


def ranked_lags(
    matrix: np.ndarray,
    target: np.ndarray,
    indices: np.ndarray,
    limit: int,
) -> list[int]:
    local_y = target[indices]
    scores: list[tuple[int, int]] = []
    for column in range(matrix.shape[1]):
        value = matrix[indices, column]
        n11 = int(np.count_nonzero((value == 1) & (local_y == 1)))
        n10 = int(np.count_nonzero((value == 1) & (local_y == 0)))
        n01 = int(np.count_nonzero((value == 0) & (local_y == 1)))
        n00 = len(indices) - n11 - n10 - n01
        scores.append((abs(n11 * n00 - n10 * n01), column + 1))
    scores.sort(reverse=True)
    return [lag for _, lag in scores[:limit]]


def build_tree(
    matrix: np.ndarray,
    target: np.ndarray,
    root_indices: np.ndarray,
    candidate_lags: list[int],
    max_depth: int,
    minimum_leaf: int,
    minimum_gain: float,
) -> dict[str, Any]:
    nodes: list[dict[str, int]] = []

    def grow(indices: np.ndarray, depth: int, used: frozenset[int]) -> int:
        zero = int(np.count_nonzero(target[indices] == 0))
        one = len(indices) - zero
        node_index = len(nodes)
        nodes.append({
            "split_lag": 0,
            "left": -1,
            "right": -1,
            "train_zero": zero,
            "train_one": one,
        })
        if (
            depth >= max_depth
            or zero == 0
            or one == 0
            or len(indices) < 2 * minimum_leaf
        ):
            return node_index

        parent_impurity = impurity(zero, one)
        best: tuple[float, int, np.ndarray, np.ndarray] | None = None
        for lag in candidate_lags:
            if lag in used:
                continue
            value = matrix[indices, lag - 1]
            left = indices[value == 0]
            right = indices[value == 1]
            if len(left) < minimum_leaf or len(right) < minimum_leaf:
                continue
            left_zero = int(np.count_nonzero(target[left] == 0))
            right_zero = int(np.count_nonzero(target[right] == 0))
            gain = parent_impurity - (
                impurity(left_zero, len(left) - left_zero)
                + impurity(right_zero, len(right) - right_zero)
            )
            if best is None or gain > best[0] or (gain == best[0] and lag < best[1]):
                best = (gain, lag, left, right)
        if best is None or best[0] < minimum_gain:
            return node_index

        _, lag, left_indices, right_indices = best
        next_used = used | {lag}
        left_node = grow(left_indices, depth + 1, next_used)
        right_node = grow(right_indices, depth + 1, next_used)
        nodes[node_index]["split_lag"] = lag
        nodes[node_index]["left"] = left_node
        nodes[node_index]["right"] = right_node
        return node_index

    grow(root_indices, 0, frozenset())
    split_lags = [row["split_lag"] for row in nodes if row["split_lag"] > 0]
    return {
        "nodes": nodes,
        "candidate_lags": candidate_lags,
        "split_count": len(split_lags),
        "leaf_count": len(nodes) - len(split_lags),
        "maximum_split_lag": max(split_lags, default=0),
        "word_scale_split_count": sum(lag > 64 for lag in split_lags),
    }


def route_row(row: np.ndarray, tree: dict[str, Any]) -> int:
    node_index = 0
    while True:
        node = tree["nodes"][node_index]
        lag = node["split_lag"]
        if lag == 0:
            return node_index
        node_index = node["right"] if int(row[lag - 1]) else node["left"]


def route_history(history: int, tree: dict[str, Any]) -> int:
    node_index = 0
    while True:
        node = tree["nodes"][node_index]
        lag = node["split_lag"]
        if lag == 0:
            return node_index
        bit = (history >> (lag - 1)) & 1
        node_index = node["right"] if bit else node["left"]


def add_count(table: dict[Any, list[int]], key: Any, target: int) -> None:
    table.setdefault(key, [0, 0])[target] += 1


def calibrate_forest(
    matrix: np.ndarray,
    nodes: np.ndarray,
    targets: np.ndarray,
    trees: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    node_counts: dict[int, list[int]] = {}
    leaf_counts: dict[tuple[int, int], list[int]] = {}
    global_counts = [0, 0]
    for index, (raw_node, raw_target) in enumerate(zip(nodes.tolist(), targets.tolist())):
        grammar_node, target = int(raw_node), int(raw_target)
        add_count(node_counts, grammar_node, target)
        global_counts[target] += 1
        tree = trees.get(grammar_node)
        if tree is not None and tree["split_count"]:
            leaf = route_row(matrix[index], tree)
            add_count(leaf_counts, (grammar_node, leaf), target)
    return {"node": node_counts, "leaf": leaf_counts, "global": global_counts}


def smoothed(counts: list[int]) -> float:
    return (counts[1] + 1.0) / (sum(counts) + 2.0)


def predict_forest(
    matrix: np.ndarray,
    nodes: np.ndarray,
    trees: dict[int, dict[str, Any]],
    calibration: dict[str, Any],
    minimum_calibration_support: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    learned: list[float] = []
    baseline: list[float] = []
    leaf_used = 0
    for index, raw_node in enumerate(nodes.tolist()):
        grammar_node = int(raw_node)
        node_counts = calibration["node"].get(grammar_node, calibration["global"])
        counts = node_counts
        tree = trees.get(grammar_node)
        if tree is not None and tree["split_count"]:
            leaf = route_row(matrix[index], tree)
            candidate = calibration["leaf"].get((grammar_node, leaf))
            if candidate is not None and sum(candidate) >= minimum_calibration_support:
                counts = candidate
                leaf_used += 1
        learned.append(smoothed(counts))
        baseline.append(smoothed(node_counts))
    return (
        np.asarray(learned, dtype=np.float64),
        np.asarray(baseline, dtype=np.float64),
        leaf_used / max(len(nodes), 1),
    )


def serializable_model(
    trees: dict[int, dict[str, Any]], calibration: dict[str, Any], history_width: int,
) -> dict[str, Any]:
    return {
        "history_width": history_width,
        "trees": [
            {"grammar_node": node} | tree for node, tree in sorted(trees.items())
        ],
        "node_counts": [
            {"grammar_node": node, "zero": counts[0], "one": counts[1]}
            for node, counts in sorted(calibration["node"].items())
        ],
        "leaf_counts": [
            {
                "grammar_node": key[0], "leaf": key[1],
                "zero": counts[0], "one": counts[1],
            }
            for key, counts in sorted(calibration["leaf"].items())
        ],
        "global_counts": calibration["global"],
    }


def fit_arm(
    name: str,
    train_ids: np.ndarray,
    calibration_ids: np.ndarray,
    test_ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print(f"[GLIM4-01C2-{name}] encode", flush=True)
    train_bits, train_choice, train_nodes, train_anchors = base.encode_stream(
        train_ids, codes, lengths, grammar
    )
    cal_bits, cal_choice, cal_nodes, cal_anchors = base.encode_stream(
        calibration_ids, codes, lengths, grammar
    )
    test_bits, test_choice, test_nodes, test_anchors = base.encode_stream(
        test_ids, codes, lengths, grammar
    )
    train_pos = base.sample_positions(
        train_choice, train_anchors, args.history_width, args.train_examples
    )
    cal_pos = base.sample_positions(
        cal_choice, cal_anchors, args.history_width, args.calibration_examples
    )
    test_pos = base.sample_positions(
        test_choice, test_anchors, args.history_width, args.test_examples
    )
    train_x = history_matrix(train_bits, train_anchors, train_pos, args.history_width)
    cal_x = history_matrix(cal_bits, cal_anchors, cal_pos, args.history_width)
    test_x = history_matrix(test_bits, test_anchors, test_pos, args.history_width)
    train_y, cal_y, test_y = train_bits[train_pos], cal_bits[cal_pos], test_bits[test_pos]
    train_node_values = train_nodes[train_pos]
    cal_node_values = cal_nodes[cal_pos]
    test_node_values = test_nodes[test_pos]

    print(f"[GLIM4-01C2-{name}] grow raw-bit trees", flush=True)
    trees: dict[int, dict[str, Any]] = {}
    for raw_node in np.unique(train_node_values).tolist():
        grammar_node = int(raw_node)
        indices = np.flatnonzero(train_node_values == grammar_node)
        if len(indices) < args.minimum_node_examples:
            continue
        candidates = ranked_lags(
            train_x, train_y, indices, min(args.candidate_lags, args.history_width)
        )
        tree = build_tree(
            train_x, train_y, indices, candidates, args.max_depth,
            args.minimum_leaf, args.minimum_gain,
        )
        if tree["split_count"]:
            trees[grammar_node] = tree

    calibration = calibrate_forest(cal_x, cal_node_values, cal_y, trees)
    learned_probability, node_probability, leaf_coverage = predict_forest(
        test_x, test_node_values, trees, calibration, args.minimum_calibration_support
    )
    learned_bpc = g401a.bpc(test_y, learned_probability)
    node_bpc = g401a.bpc(test_y, node_probability)
    choice_bits_per_character = float(test_choice.sum() / len(test_ids))
    split_count = sum(tree["split_count"] for tree in trees.values())
    word_scale_split_count = sum(tree["word_scale_split_count"] for tree in trees.values())
    maximum_split_lag = max(
        (tree["maximum_split_lag"] for tree in trees.values()), default=0
    )
    metrics = {
        "arm": name,
        "train_stream_bits": len(train_bits),
        "calibration_stream_bits": len(cal_bits),
        "test_stream_bits": len(test_bits),
        "choice_bits_per_character": choice_bits_per_character,
        "train_examples": len(train_y),
        "calibration_examples": len(cal_y),
        "test_examples": len(test_y),
        "trained_grammar_nodes": len(trees),
        "split_count": split_count,
        "leaf_count": sum(tree["leaf_count"] for tree in trees.values()),
        "word_scale_split_count": word_scale_split_count,
        "maximum_split_lag": maximum_split_lag,
        "calibrated_leaf_entries": len(calibration["leaf"]),
        "heldout_leaf_coverage": leaf_coverage,
        "learned_choice_bit_bpc": learned_bpc,
        "grammar_node_choice_bit_bpc": node_bpc,
        "context_choice_bit_bpc_gain": node_bpc - learned_bpc,
        "estimated_character_bpc": learned_bpc * choice_bits_per_character,
        "estimated_grammar_node_character_bpc": node_bpc * choice_bits_per_character,
        "accuracy": float(np.mean((learned_probability >= 0.5) == test_y)),
        "model": serializable_model(trees, calibration, args.history_width),
    }
    runtime_model = {
        "history_width": args.history_width,
        "trees": trees,
        "calibration": calibration,
        "minimum_calibration_support": args.minimum_calibration_support,
    }
    return metrics, runtime_model


def query_probability(history: int, grammar_node: int, model: dict[str, Any]) -> float:
    calibration = model["calibration"]
    node_counts = calibration["node"].get(grammar_node, calibration["global"])
    counts = node_counts
    tree = model["trees"].get(grammar_node)
    if tree is not None:
        leaf = route_history(history, tree)
        candidate = calibration["leaf"].get((grammar_node, leaf))
        if candidate is not None and sum(candidate) >= model["minimum_calibration_support"]:
            counts = candidate
    return smoothed(counts)


def generate(
    prompt: str,
    characters: int,
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    model: dict[str, Any],
) -> dict[str, Any]:
    mask = (1 << model["history_width"]) - 1
    history = 0
    for bit in base.encode_text(prompt, chars, codes, lengths):
        history = ((history << 1) | bit) & mask
    output: list[str] = []
    node = 0
    context_history = history
    emitted_bits = 0
    rng = np.random.default_rng(SEED + 77)
    while len(output) < characters and emitted_bits < characters * 64:
        child0, child1 = grammar.child0[node], grammar.child1[node]
        if child0 < 0 and child1 < 0:
            legal_index = grammar.terminal[node]
            if legal_index < 0:
                raise RuntimeError("grammar reached dead nonterminal")
            output.append(grammar.character(legal_index))
            node = 0
            context_history = history
            continue
        if child0 < 0:
            bit = 1
        elif child1 < 0:
            bit = 0
        else:
            bit = int(rng.random() < query_probability(context_history, node, model))
        node = grammar.child1[node] if bit else grammar.child0[node]
        if node < 0:
            raise RuntimeError("generator left legal grammar")
        history = ((history << 1) | bit) & mask
        emitted_bits += 1
    continuation = "".join(output)
    special_count = sum(not g712.is_hangul(character) for character in output)
    return {
        "prompt": prompt,
        "continuation": continuation,
        "characters": len(output),
        "emitted_bits": emitted_bits,
        "legal_complete": len(output) == characters,
        "special_fraction": special_count / max(len(output), 1),
        "unique_character_fraction": len(set(output)) / max(len(output), 1),
        "mode": "seeded sampling from grammar-node conditional raw-bit leaves",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--calibration-chars", type=int, default=25_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    parser.add_argument("--history-width", type=int, default=256)
    parser.add_argument("--train-examples", type=int, default=120_000)
    parser.add_argument("--calibration-examples", type=int, default=40_000)
    parser.add_argument("--test-examples", type=int, default=60_000)
    parser.add_argument("--candidate-lags", type=int, default=64)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--minimum-node-examples", type=int, default=256)
    parser.add_argument("--minimum-leaf", type=int, default=64)
    parser.add_argument("--minimum-gain", type=float, default=1.0)
    parser.add_argument("--minimum-calibration-support", type=int, default=16)
    parser.add_argument("--word-audit-chars", type=int, default=1_000_000)
    parser.add_argument("--word-types", type=int, default=5_000)
    parser.add_argument("--generation-characters", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.history_width < 65:
        raise ValueError("word-scale audit requires history width >=65")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[: args.word_audit_chars], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED, True
    )
    specials = [character for character in chars if not g712.is_hangul(character)]
    grammar = base.LegalGrammar(specials)
    train_ids = all_train[: args.train_chars]
    calibration_ids = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test_ids = all_val[: args.test_chars]
    words = base.extract_words(all_train[: args.word_audit_chars], chars)

    arms: dict[str, Any] = {}
    runtime_models: dict[str, Any] = {}
    word_audits: dict[str, Any] = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
    ):
        word_audits[name] = base.word_state_audit(
            words, codes, lengths, args.history_width, args.word_types
        )
        arms[name], runtime_models[name] = fit_arm(
            name, train_ids, calibration_ids, test_ids,
            codes, lengths, grammar, args,
        )

    generation = generate(
        "나는 ", args.generation_characters, chars,
        true_codes, true_lengths, grammar, runtime_models["TRUE"],
    )
    gates = {
        "true_exact_word_collision_zero": word_audits["TRUE"]["exact_signature_collisions"] == 0,
        "true_model_word_collision_zero": word_audits["TRUE"]["model_state_collisions"] == 0,
        "true_weighted_word_coverage_ge_0_95": word_audits["TRUE"]["weighted_exact_coverage"] >= 0.95,
        "true_beats_grammar_node_prior": arms["TRUE"]["context_choice_bit_bpc_gain"] > 0.0,
        "true_leaf_coverage_ge_0_25": arms["TRUE"]["heldout_leaf_coverage"] >= 0.25,
        "true_uses_word_scale_lag": arms["TRUE"]["word_scale_split_count"] > 0,
        "legal_generation": generation["legal_complete"],
        "generation_special_fraction_lt_0_25": generation["special_fraction"] < 0.25,
        "generation_unique_fraction_gt_0_10": generation["unique_character_fraction"] > 0.10,
        "prefix_free_legal_grammar": bool(grammar.audit["prefix_free"]),
    }
    verdict = (
        "PASS_GLIM4_01C2_RAW_BIT_FOREST"
        if all(gates.values())
        else "HOLD_GLIM4_01C2_RAW_BIT_FOREST"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "algorithm": {
            "state": "last-256 raw executable GLIM bits at character start",
            "learner": "grammar-node conditioned raw-lag Boolean decision forest",
            "model_values": "split lag integers and calibration zero/one counts",
            "forbidden_shortcut": "no token/context ID, future sketch, embedding, or successor slot",
            "float_boundary": "split comparison and heldout probability/log2 reporting",
        },
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "cache_sha256": base.sha256_file(args.cache),
            "train_ids_sha256": base.array_sha256(train_ids),
            "calibration_ids_sha256": base.array_sha256(calibration_ids),
            "test_ids_sha256": base.array_sha256(test_ids),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "legal_grammar_audit": grammar.audit,
        },
        "word_state_audits": word_audits,
        "arms": arms,
        "true_minus_shuffle_character_bpc": (
            arms["SHUFFLE"]["estimated_character_bpc"]
            - arms["TRUE"]["estimated_character_bpc"]
        ),
        "generation": generation,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, row in arms.items():
        print(
            f"[{name}] bit_bpc={row['learned_choice_bit_bpc']:.6f} "
            f"node={row['grammar_node_choice_bit_bpc']:.6f} "
            f"gain={row['context_choice_bit_bpc_gain']:+.6f} "
            f"coverage={row['heldout_leaf_coverage']:.3f} "
            f"splits={row['split_count']} long={row['word_scale_split_count']}",
            flush=True,
        )
    print(f"[GEN] {generation['continuation']!r}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
