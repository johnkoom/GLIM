#!/usr/bin/env python3
"""GLIM4-01C3: boundary-aligned raw GLIM bit law learner."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BITFLOW_RULE_LEARNING_GATE as g401a
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SMALL.json"
MATCHED_RAW_FOREST = ROOT / "GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_SMALL.json"
SCHEMA = "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_V1"
SEED = 40_101_403


def feature_descriptors(max_back: int, slot_bits: int) -> list[dict[str, int | str]]:
    rows: list[dict[str, int | str]] = []
    for char_back in range(1, max_back + 1):
        for bit_from_end in range(slot_bits):
            rows.append({
                "char_back": char_back,
                "bit_from_end": bit_from_end,
                "channel": "content",
            })
            rows.append({
                "char_back": char_back,
                "bit_from_end": bit_from_end,
                "channel": "valid",
            })
    return rows


def character_starts(ids: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    widths = lengths[ids].astype(np.int64, copy=False)
    starts = np.empty(len(ids), dtype=np.int64)
    starts[0] = 0
    if len(ids) > 1:
        starts[1:] = np.cumsum(widths[:-1], dtype=np.int64)
    return starts, widths


def aligned_history_matrix(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    anchors: np.ndarray,
    positions: np.ndarray,
    history_width: int,
    max_back: int,
    slot_bits: int,
) -> np.ndarray:
    starts, _ = character_starts(ids, lengths)
    current_starts = anchors[positions]
    character_indices = np.searchsorted(starts, current_starts, side="left")
    if not np.array_equal(starts[character_indices], current_starts):
        raise RuntimeError("choice anchor did not map to a character boundary")
    matrix = np.zeros((len(positions), max_back * slot_bits * 2), dtype=np.uint8)
    row_indices = np.arange(len(positions), dtype=np.int64)
    for char_back in range(1, max_back + 1):
        previous_indices = character_indices - char_back
        existing = previous_indices >= 0
        safe_indices = np.maximum(previous_indices, 0)
        tokens = ids[safe_indices]
        word_codes = codes[tokens].astype(np.uint64, copy=False)
        word_lengths = lengths[tokens].astype(np.int64, copy=False)
        previous_starts = starts[safe_indices]
        block = (char_back - 1) * slot_bits * 2
        for bit_from_end in range(slot_bits):
            valid = existing & (bit_from_end < word_lengths)
            bit_positions = previous_starts + word_lengths - 1 - bit_from_end
            lag = current_starts - bit_positions
            valid &= (lag >= 1) & (lag <= history_width)
            selected = row_indices[valid]
            if len(selected) == 0:
                continue
            content_column = block + bit_from_end * 2
            matrix[selected, content_column] = (
                (word_codes[valid] >> np.uint64(bit_from_end)) & np.uint64(1)
            ).astype(np.uint8)
            matrix[selected, content_column + 1] = 1
    return matrix


def feature_vector_from_codewords(
    previous: list[tuple[int, int]],
    history_width: int,
    max_back: int,
    slot_bits: int,
) -> np.ndarray:
    vector = np.zeros(max_back * slot_bits * 2, dtype=np.uint8)
    newer_bits = 0
    for char_back, (code, length) in enumerate(reversed(previous[-max_back:]), start=1):
        block = (char_back - 1) * slot_bits * 2
        for bit_from_end in range(min(length, slot_bits)):
            lag = newer_bits + length - bit_from_end
            if lag > history_width:
                continue
            column = block + bit_from_end * 2
            vector[column] = (code >> bit_from_end) & 1
            vector[column + 1] = 1
        newer_bits += length
        if newer_bits >= history_width:
            break
    return vector


def losses(targets: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    selected = np.where(targets == 1, probabilities, 1.0 - probabilities)
    return -np.log2(np.clip(selected, 1e-12, 1.0))


def causal_audit(
    matrix: np.ndarray,
    nodes: np.ndarray,
    targets: np.ndarray,
    trees: dict[int, dict[str, Any]],
    calibration: dict[str, Any],
    minimum_support: int,
    descriptors: list[dict[str, int | str]],
    arm_seed: int,
) -> dict[str, Any]:
    clean_probability, _, clean_coverage = forest.predict_forest(
        matrix, nodes, trees, calibration, minimum_support
    )
    clean_loss = losses(targets, clean_probability)
    permutation = causal.node_conditional_permutation(nodes, arm_seed)
    far_columns = np.asarray(
        [index for index, row in enumerate(descriptors) if int(row["char_back"]) >= 4],
        dtype=np.int64,
    )
    near_columns = np.asarray(
        [index for index, row in enumerate(descriptors) if int(row["char_back"]) <= 3],
        dtype=np.int64,
    )

    far = matrix.copy()
    far[:, far_columns] = matrix[permutation][:, far_columns]
    far_probability, _, far_coverage = forest.predict_forest(
        far, nodes, trees, calibration, minimum_support
    )
    del far

    near = matrix.copy()
    near[:, near_columns] = matrix[permutation][:, near_columns]
    near_probability, _, near_coverage = forest.predict_forest(
        near, nodes, trees, calibration, minimum_support
    )
    del near

    far_loss = losses(targets, far_probability)
    near_loss = losses(targets, near_probability)
    return {
        "clean_choice_bit_bpc": float(np.mean(clean_loss)),
        "clean_leaf_coverage": clean_coverage,
        "far_definition": "boundary-aligned char_back>=4 content+valid channels",
        "near_definition": "boundary-aligned char_back<=3 content+valid channels",
        "shuffle_contract": "feature blocks permuted within grammar node; target/model/other block fixed",
        "far_shuffle": causal.block_ci(far_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(far_loss)),
            "leaf_coverage": far_coverage,
        },
        "near_shuffle": causal.block_ci(near_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(near_loss)),
            "leaf_coverage": near_coverage,
        },
    }


def split_audit(
    trees: dict[int, dict[str, Any]], descriptors: list[dict[str, int | str]],
) -> dict[str, Any]:
    features = [
        node["split_lag"] - 1
        for tree in trees.values()
        for node in tree["nodes"]
        if node["split_lag"] > 0
    ]
    char_back_counts: dict[int, int] = {}
    channel_counts: dict[str, int] = {}
    for feature in features:
        row = descriptors[feature]
        back = int(row["char_back"])
        channel = str(row["channel"])
        char_back_counts[back] = char_back_counts.get(back, 0) + 1
        channel_counts[channel] = channel_counts.get(channel, 0) + 1
    return {
        "split_count": len(features),
        "char_back_counts": char_back_counts,
        "channel_counts": channel_counts,
        "far_split_count": sum(
            count for back, count in char_back_counts.items() if back >= 4
        ),
        "maximum_char_back": max(char_back_counts, default=0),
    }


def serializable_model(
    trees: dict[int, dict[str, Any]],
    calibration: dict[str, Any],
    descriptors: list[dict[str, int | str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    core = forest.serializable_model(trees, calibration, args.history_width)
    core["addressing"] = {
        "max_back": args.max_back,
        "slot_bits": args.slot_bits,
        "feature_descriptors": descriptors,
    }
    return core


def fit_arm(
    name: str,
    train_ids: np.ndarray,
    calibration_ids: np.ndarray,
    test_ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    args: argparse.Namespace,
    descriptors: list[dict[str, int | str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    print(f"[GLIM4-01C3-{name}] encode and boundary-align", flush=True)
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
    train_x = aligned_history_matrix(
        train_ids, codes, lengths, train_anchors, train_pos,
        args.history_width, args.max_back, args.slot_bits,
    )
    cal_x = aligned_history_matrix(
        calibration_ids, codes, lengths, cal_anchors, cal_pos,
        args.history_width, args.max_back, args.slot_bits,
    )
    test_x = aligned_history_matrix(
        test_ids, codes, lengths, test_anchors, test_pos,
        args.history_width, args.max_back, args.slot_bits,
    )
    train_y, cal_y, test_y = train_bits[train_pos], cal_bits[cal_pos], test_bits[test_pos]
    train_node_values = train_nodes[train_pos]
    cal_node_values = cal_nodes[cal_pos]
    test_node_values = test_nodes[test_pos]

    print(f"[GLIM4-01C3-{name}] grow aligned raw-bit laws", flush=True)
    trees: dict[int, dict[str, Any]] = {}
    for raw_node in np.unique(train_node_values).tolist():
        grammar_node = int(raw_node)
        indices = np.flatnonzero(train_node_values == grammar_node)
        if len(indices) < args.minimum_node_examples:
            continue
        candidates = forest.ranked_lags(
            train_x, train_y, indices, min(args.candidate_features, train_x.shape[1])
        )
        tree = forest.build_tree(
            train_x, train_y, indices, candidates, args.max_depth,
            args.minimum_leaf, args.minimum_gain,
        )
        if tree["split_count"]:
            trees[grammar_node] = tree

    calibration = forest.calibrate_forest(cal_x, cal_node_values, cal_y, trees)
    probability, node_probability, leaf_coverage = forest.predict_forest(
        test_x, test_node_values, trees, calibration, args.minimum_calibration_support
    )
    learned_bpc = g401a.bpc(test_y, probability)
    node_bpc = g401a.bpc(test_y, node_probability)
    choice_bits_per_character = float(test_choice.sum() / len(test_ids))
    splits = split_audit(trees, descriptors)
    causal_result = causal_audit(
        test_x, test_node_values, test_y, trees, calibration,
        args.minimum_calibration_support, descriptors,
        SEED + (0 if name == "TRUE" else 1),
    )
    metrics = {
        "arm": name,
        "choice_bits_per_character": choice_bits_per_character,
        "train_examples": len(train_y),
        "calibration_examples": len(cal_y),
        "test_examples": len(test_y),
        "trained_grammar_nodes": len(trees),
        "split_audit": splits,
        "heldout_leaf_coverage": leaf_coverage,
        "learned_choice_bit_bpc": learned_bpc,
        "grammar_node_choice_bit_bpc": node_bpc,
        "context_choice_bit_bpc_gain": node_bpc - learned_bpc,
        "estimated_character_bpc": learned_bpc * choice_bits_per_character,
        "estimated_grammar_node_character_bpc": node_bpc * choice_bits_per_character,
        "accuracy": float(np.mean((probability >= 0.5) == test_y)),
        "causal_word_flow": causal_result,
        "model": serializable_model(trees, calibration, descriptors, args),
    }
    runtime_model = {
        "history_width": args.history_width,
        "max_back": args.max_back,
        "slot_bits": args.slot_bits,
        "trees": trees,
        "calibration": calibration,
        "minimum_calibration_support": args.minimum_calibration_support,
    }
    return metrics, runtime_model


def query_probability(
    features: np.ndarray, grammar_node: int, model: dict[str, Any],
) -> float:
    calibration = model["calibration"]
    node_counts = calibration["node"].get(grammar_node, calibration["global"])
    counts = node_counts
    tree = model["trees"].get(grammar_node)
    if tree is not None:
        leaf = forest.route_row(features, tree)
        candidate = calibration["leaf"].get((grammar_node, leaf))
        if candidate is not None and sum(candidate) >= model["minimum_calibration_support"]:
            counts = candidate
    return forest.smoothed(counts)


def prompt_codewords(
    prompt: str, chars: list[str], codes: np.ndarray, lengths: np.ndarray,
) -> list[tuple[int, int]]:
    lookup = {character: index for index, character in enumerate(chars)}
    return [
        (int(codes[lookup.get(character, 0)]), int(lengths[lookup.get(character, 0)]))
        for character in prompt
    ]


def generate(
    prompt: str,
    characters: int,
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    model: dict[str, Any],
) -> dict[str, Any]:
    previous = prompt_codewords(prompt, chars, codes, lengths)
    output: list[str] = []
    node = 0
    current_code = 0
    current_length = 0
    emitted_bits = 0
    features = feature_vector_from_codewords(
        previous, model["history_width"], model["max_back"], model["slot_bits"]
    )
    rng = np.random.default_rng(SEED + 77)
    while len(output) < characters and emitted_bits < characters * 64:
        child0, child1 = grammar.child0[node], grammar.child1[node]
        if child0 < 0 and child1 < 0:
            legal_index = grammar.terminal[node]
            if legal_index < 0:
                raise RuntimeError("grammar reached dead nonterminal")
            output.append(grammar.character(legal_index))
            previous.append((current_code, current_length))
            node = 0
            current_code = 0
            current_length = 0
            features = feature_vector_from_codewords(
                previous, model["history_width"], model["max_back"], model["slot_bits"]
            )
            continue
        if child0 < 0:
            bit = 1
        elif child1 < 0:
            bit = 0
        else:
            bit = int(rng.random() < query_probability(features, node, model))
        node = grammar.child1[node] if bit else grammar.child0[node]
        if node < 0:
            raise RuntimeError("generator left legal grammar")
        current_code = (current_code << 1) | bit
        current_length += 1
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
        "mode": "seeded sampling from boundary-aligned raw-bit laws",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--calibration-chars", type=int, default=25_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    parser.add_argument("--history-width", type=int, default=256)
    parser.add_argument("--max-back", type=int, default=8)
    parser.add_argument("--slot-bits", type=int, default=49)
    parser.add_argument("--train-examples", type=int, default=120_000)
    parser.add_argument("--calibration-examples", type=int, default=40_000)
    parser.add_argument("--test-examples", type=int, default=60_000)
    parser.add_argument("--candidate-features", type=int, default=64)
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
    if args.slot_bits < 49 or args.max_back < 4:
        raise ValueError("registered contract requires all 49 code bits and char_back>=4")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[: args.word_audit_chars], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True
    )
    specials = [character for character in chars if not g712.is_hangul(character)]
    grammar = base.LegalGrammar(specials)
    train_ids = all_train[: args.train_chars]
    calibration_ids = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test_ids = all_val[: args.test_chars]
    words = base.extract_words(all_train[: args.word_audit_chars], chars)
    descriptors = feature_descriptors(args.max_back, args.slot_bits)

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
            codes, lengths, grammar, args, descriptors,
        )

    generation = generate(
        "나는 ", args.generation_characters, chars,
        true_codes, true_lengths, grammar, runtime_models["TRUE"],
    )
    matched_raw_bpc = None
    if MATCHED_RAW_FOREST.exists() and args.train_chars == 100_000:
        matched = json.loads(MATCHED_RAW_FOREST.read_text(encoding="utf-8"))
        matched_raw_bpc = float(matched["arms"]["TRUE"]["estimated_character_bpc"])
    gates = {
        "true_exact_word_collision_zero": word_audits["TRUE"]["exact_signature_collisions"] == 0,
        "true_model_word_collision_zero": word_audits["TRUE"]["model_state_collisions"] == 0,
        "true_beats_grammar_node_prior": arms["TRUE"]["context_choice_bit_bpc_gain"] > 0.0,
        "true_beats_shuffle_character_bpc": (
            arms["TRUE"]["estimated_character_bpc"]
            < arms["SHUFFLE"]["estimated_character_bpc"]
        ),
        "true_far_shuffle_hurts": arms["TRUE"]["causal_word_flow"]["far_shuffle"]["delta_bpc"] > 0.0,
        "true_far_shuffle_ci_positive": arms["TRUE"]["causal_word_flow"]["far_shuffle"]["ci95_low"] > 0.0,
        "near_shuffle_positive_control": arms["TRUE"]["causal_word_flow"]["near_shuffle"]["ci95_low"] > 0.0,
        "true_far_split_exists": arms["TRUE"]["split_audit"]["far_split_count"] > 0,
        "legal_generation": generation["legal_complete"],
        "generation_special_fraction_le_0_30": generation["special_fraction"] <= 0.30,
        "generation_unique_fraction_gt_0_10": generation["unique_character_fraction"] > 0.10,
        "prefix_free_legal_grammar": bool(grammar.audit["prefix_free"]),
    }
    if matched_raw_bpc is not None:
        gates["beats_matched_raw_lag_forest"] = (
            arms["TRUE"]["estimated_character_bpc"] < matched_raw_bpc
        )
    verdict = (
        "PASS_GLIM4_01C3_CAUSAL_BOUNDARY_ALIGNED_FLOW"
        if all(gates.values())
        else "HOLD_GLIM4_01C3_BOUNDARY_ALIGNED_FLOW"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "algorithm": {
            "state": "same last-256 raw executable GLIM bits at character start",
            "addressing": "grammar-boundary aligned (char_back, bit_from_end, content/valid)",
            "learner": "grammar-node conditioned Boolean decision laws",
            "forbidden_shortcut": "no token/context ID state, embedding, future sketch, or successor ledger",
        },
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "cache_sha256": base.sha256_file(args.cache),
            "matched_raw_forest": str(MATCHED_RAW_FOREST),
            "matched_raw_forest_sha256": (
                base.sha256_file(MATCHED_RAW_FOREST) if MATCHED_RAW_FOREST.exists() else None
            ),
            "train_ids_sha256": base.array_sha256(train_ids),
            "calibration_ids_sha256": base.array_sha256(calibration_ids),
            "test_ids_sha256": base.array_sha256(test_ids),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "legal_grammar_audit": grammar.audit,
        },
        "word_state_audits": word_audits,
        "arms": arms,
        "matched_raw_forest_true_character_bpc": matched_raw_bpc,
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
        far = row["causal_word_flow"]["far_shuffle"]
        print(
            f"[{name}] char_bpc={row['estimated_character_bpc']:.6f} "
            f"node_gain={row['context_choice_bit_bpc_gain']:+.6f} "
            f"far_shuffle={far['delta_bpc']:+.6f} "
            f"CI=[{far['ci95_low']:+.6f},{far['ci95_high']:+.6f}] "
            f"far_splits={row['split_audit']['far_split_count']}",
            flush=True,
        )
    print(f"[GEN] {generation['continuation']!r}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
