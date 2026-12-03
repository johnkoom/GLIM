#!/usr/bin/env python3
"""GLIM4-01: isolated residual over complete pairwise XOR graph of eight GLIM slots."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_ISOLATED_RELATION_RESIDUAL_LOCAL as isolated
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_COMPLETE_XOR_RELATION_GRAPH_SMALL.json"
MATCHED_ADJACENT = ROOT / "GLIM4_01_ISOLATED_RELATION_RESIDUAL_SMALL.json"
SCHEMA = "GLIM4_01_COMPLETE_XOR_RELATION_GRAPH_V1"
SEED = 40_101_409


def complete_relation_descriptors(max_back: int, slot_bits: int):
    rows = []
    for older in range(2, max_back + 1):
        for newer in range(1, older):
            for bit_from_end in range(slot_bits):
                rows.append({
                    "char_back": older,
                    "newer_char_back": newer,
                    "older_char_back": older,
                    "edge_distance": older - newer,
                    "bit_from_end": bit_from_end,
                    "channel": "pair_xor",
                })
                rows.append({
                    "char_back": older,
                    "newer_char_back": newer,
                    "older_char_back": older,
                    "edge_distance": older - newer,
                    "bit_from_end": bit_from_end,
                    "channel": "pair_both_valid",
                })
    return rows


def complete_relation_matrix(raw: np.ndarray, max_back: int, slot_bits: int):
    blocks = []
    for older in range(2, max_back + 1):
        for newer in range(1, older):
            newer_start = (newer - 1) * slot_bits * 2
            older_start = (older - 1) * slot_bits * 2
            values = np.zeros((len(raw), slot_bits * 2), dtype=np.uint8)
            newer_content = raw[:, newer_start : newer_start + slot_bits * 2 : 2]
            newer_valid = raw[:, newer_start + 1 : newer_start + slot_bits * 2 : 2]
            older_content = raw[:, older_start : older_start + slot_bits * 2 : 2]
            older_valid = raw[:, older_start + 1 : older_start + slot_bits * 2 : 2]
            both = newer_valid & older_valid
            values[:, 0::2] = (newer_content ^ older_content) & both
            values[:, 1::2] = both
            blocks.append(values)
    return np.concatenate(blocks, axis=1)


def edge_split_audit(model, descriptors):
    distance_counts = {}
    channel_counts = {}
    for tree in model["relation_residual"]["trees"]:
        for node in tree["nodes"]:
            feature = int(node["split_lag"]) - 1
            if feature < 0:
                continue
            row = descriptors[feature]
            distance = int(row["edge_distance"])
            channel = str(row["channel"])
            distance_counts[distance] = distance_counts.get(distance, 0) + 1
            channel_counts[channel] = channel_counts.get(channel, 0) + 1
    return {
        "distance_counts": distance_counts,
        "channel_counts": channel_counts,
        "total": sum(distance_counts.values()),
        "nonadjacent": sum(
            count for distance, count in distance_counts.items() if int(distance) >= 2
        ),
        "maximum_distance": max((int(value) for value in distance_counts), default=0),
    }


def parse_args():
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
    parser.add_argument("--base-weight-fit-fraction", type=float, default=0.75)
    parser.add_argument("--residual-minimum-gain", type=float, default=0.10)
    parser.add_argument("--residual-regularization", type=float, default=4.0)
    parser.add_argument("--maximum-leaf-value", type=float, default=4.0)
    parser.add_argument("--word-audit-chars", type=int, default=1_000_000)
    parser.add_argument("--word-types", type=int, default=5_000)
    parser.add_argument("--generation-characters", type=int, default=64)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.history_width != 256 or args.max_back != 8 or args.slot_bits < 49:
        raise ValueError("registered complete graph fixes state256/back8/full49")
    isolated.relation_only_matrix = complete_relation_matrix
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
    grammar = base.LegalGrammar(
        [character for character in chars if not g712.is_hangul(character)]
    )
    train_ids = all_train[: args.train_chars]
    calibration_ids = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test_ids = all_val[: args.test_chars]
    words = base.extract_words(all_train[: args.word_audit_chars], chars)
    raw_descriptors = aligned.feature_descriptors(args.max_back, args.slot_bits)
    relation_descriptors = complete_relation_descriptors(args.max_back, args.slot_bits)
    columns = composer.lane_columns(raw_descriptors)

    arms = {}
    runtime_models = {}
    word_audits = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
    ):
        word_audits[name] = base.word_state_audit(
            words, codes, lengths, args.history_width, args.word_types
        )
        arms[name], runtime_models[name] = isolated.fit_arm(
            name, train_ids, calibration_ids, test_ids,
            codes, lengths, grammar, raw_descriptors, relation_descriptors,
            columns, args,
        )
        arms[name]["edge_split_audit"] = edge_split_audit(
            arms[name]["model"], relation_descriptors
        )
    generation = isolated.generate(
        "나는 ", args.generation_characters, chars,
        true_codes, true_lengths, grammar, runtime_models["TRUE"],
    )
    matched = json.loads(MATCHED_ADJACENT.read_text(encoding="utf-8"))
    matched_bpc = float(matched["arms"]["TRUE"]["estimated_character_bpc"])
    removal = arms["TRUE"]["causal_relation_residual"]["remove_relation_lane"]
    shuffled = arms["TRUE"]["causal_relation_residual"]["shuffle_relation_lane"]
    gates = {
        "true_exact_word_collision_zero": word_audits["TRUE"]["exact_signature_collisions"] == 0,
        "true_model_word_collision_zero": word_audits["TRUE"]["model_state_collisions"] == 0,
        "true_beats_adjacent_relation": arms["TRUE"]["estimated_character_bpc"] < matched_bpc,
        "true_nonadjacent_edge_selected": arms["TRUE"]["edge_split_audit"]["nonadjacent"] > 0,
        "true_relation_weight_positive": arms["TRUE"]["selected_residual_weights"]["RELATION"] > 0.0,
        "true_relation_removal_ci_positive": removal["ci95_low"] > 0.0,
        "true_relation_shuffle_ci_positive": shuffled["ci95_low"] > 0.0,
        "true_beats_shuffle": (
            arms["TRUE"]["estimated_character_bpc"]
            < arms["SHUFFLE"]["estimated_character_bpc"]
        ),
        "legal_generation": generation["legal_complete"],
        "generation_unique_fraction_gt_0_10": generation["unique_character_fraction"] > 0.10,
        "prefix_free_legal_grammar": bool(grammar.audit["prefix_free"]),
    }
    verdict = (
        "PASS_GLIM4_01_COMPLETE_XOR_RELATION_GRAPH"
        if all(gates.values()) else "HOLD_GLIM4_01_COMPLETE_XOR_RELATION_GRAPH"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "algorithm": {
            "state": "same state256/back8 raw GLIM flow",
            "relation_model": "complete 28-edge pairwise XOR/both-valid graph",
            "learner": "unchanged isolated-relation residual C5X",
        },
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "cache_sha256": base.sha256_file(args.cache),
            "matched_adjacent_sha256": base.sha256_file(MATCHED_ADJACENT),
            "train_ids_sha256": base.array_sha256(train_ids),
            "calibration_ids_sha256": base.array_sha256(calibration_ids),
            "test_ids_sha256": base.array_sha256(test_ids),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "legal_grammar_audit": grammar.audit,
        },
        "word_state_audits": word_audits,
        "arms": arms,
        "matched_adjacent_true_character_bpc": matched_bpc,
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
        audit = row["edge_split_audit"]
        print(
            f"[{name}] char_bpc={row['estimated_character_bpc']:.6f} "
            f"edges={audit['total']} nonadj={audit['nonadjacent']} "
            f"relation_weight={row['selected_residual_weights']['RELATION']:.2f}",
            flush=True,
        )
    print(f"[GEN] {generation['continuation']!r}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
