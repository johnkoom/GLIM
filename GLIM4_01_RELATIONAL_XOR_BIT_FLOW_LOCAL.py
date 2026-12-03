#!/usr/bin/env python3
"""GLIM4-01: C5X learner over raw boundary bits plus adjacent-code XOR relations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_LOCAL as crossfit
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_RESIDUAL_WORD_BIT_LAW_LOCAL as residual
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_RELATIONAL_XOR_BIT_FLOW_SMALL.json"
MATCHED_C5X = ROOT / "GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_SMALL.json"
SCHEMA = "GLIM4_01_RELATIONAL_XOR_BIT_FLOW_V1"
SEED = 40_101_407

ORIGINAL_MATRIX = aligned.aligned_history_matrix
ORIGINAL_VECTOR = aligned.feature_vector_from_codewords


def relational_descriptors(max_back: int, slot_bits: int) -> list[dict[str, int | str]]:
    rows = aligned.feature_descriptors(max_back, slot_bits)
    for older in range(2, max_back + 1):
        newer = older - 1
        for bit_from_end in range(slot_bits):
            rows.append({
                "char_back": older,
                "newer_char_back": newer,
                "older_char_back": older,
                "bit_from_end": bit_from_end,
                "channel": "adjacent_xor",
            })
            rows.append({
                "char_back": older,
                "newer_char_back": newer,
                "older_char_back": older,
                "bit_from_end": bit_from_end,
                "channel": "adjacent_both_valid",
            })
    return rows


def append_relations(raw: np.ndarray, max_back: int, slot_bits: int) -> np.ndarray:
    blocks = [raw]
    for older in range(2, max_back + 1):
        newer = older - 1
        newer_start = (newer - 1) * slot_bits * 2
        older_start = (older - 1) * slot_bits * 2
        relation = np.zeros((len(raw), slot_bits * 2), dtype=np.uint8)
        newer_content = raw[:, newer_start : newer_start + slot_bits * 2 : 2]
        newer_valid = raw[:, newer_start + 1 : newer_start + slot_bits * 2 : 2]
        older_content = raw[:, older_start : older_start + slot_bits * 2 : 2]
        older_valid = raw[:, older_start + 1 : older_start + slot_bits * 2 : 2]
        both = newer_valid & older_valid
        relation[:, 0::2] = (newer_content ^ older_content) & both
        relation[:, 1::2] = both
        blocks.append(relation)
    return np.concatenate(blocks, axis=1)


def relational_history_matrix(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    anchors: np.ndarray,
    positions: np.ndarray,
    history_width: int,
    max_back: int,
    slot_bits: int,
) -> np.ndarray:
    raw = ORIGINAL_MATRIX(
        ids, codes, lengths, anchors, positions,
        history_width, max_back, slot_bits,
    )
    return append_relations(raw, max_back, slot_bits)


def relational_feature_vector(
    previous: list[tuple[int, int]],
    history_width: int,
    max_back: int,
    slot_bits: int,
) -> np.ndarray:
    raw = ORIGINAL_VECTOR(previous, history_width, max_back, slot_bits)
    return append_relations(raw.reshape(1, -1), max_back, slot_bits)[0]


def relation_split_audit(
    model: dict[str, Any], descriptors: list[dict[str, int | str]],
) -> dict[str, Any]:
    counts = {"base": 0, "residual": 0}
    by_channel: dict[str, int] = {}
    for group_name, lane_names in (
        ("base", residual.BASE_LANES),
        ("residual", residual.RESIDUAL_LANES),
    ):
        group = model[f"{group_name}_lanes"]
        for lane in lane_names:
            columns = group[lane]["columns"]
            for tree in group[lane]["trees"]:
                for node in tree["nodes"]:
                    local_feature = int(node["split_lag"]) - 1
                    if local_feature < 0:
                        continue
                    global_feature = int(columns[local_feature])
                    channel = str(descriptors[global_feature]["channel"])
                    if channel.startswith("adjacent_"):
                        counts[group_name] += 1
                        by_channel[channel] = by_channel.get(channel, 0) + 1
    return counts | {"by_channel": by_channel, "total": counts["base"] + counts["residual"]}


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
    parser.add_argument("--base-weight-fit-fraction", type=float, default=0.75)
    parser.add_argument("--residual-minimum-gain", type=float, default=0.10)
    parser.add_argument("--residual-regularization", type=float, default=4.0)
    parser.add_argument("--maximum-leaf-value", type=float, default=4.0)
    parser.add_argument("--word-audit-chars", type=int, default=1_000_000)
    parser.add_argument("--word-types", type=int, default=5_000)
    parser.add_argument("--generation-characters", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.history_width != 256 or args.max_back != 8 or args.slot_bits < 49:
        raise ValueError("registered relation scout fixes state256/back8/full49")
    aligned.aligned_history_matrix = relational_history_matrix
    aligned.feature_vector_from_codewords = relational_feature_vector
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
    descriptors = relational_descriptors(args.max_back, args.slot_bits)
    columns = composer.lane_columns(descriptors)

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
        arms[name], runtime_models[name] = crossfit.fit_arm(
            name, train_ids, calibration_ids, test_ids,
            codes, lengths, grammar, descriptors, columns, args,
        )
        arms[name]["relation_split_audit"] = relation_split_audit(
            arms[name]["model"], descriptors
        )
    generation = residual.generate(
        "나는 ", args.generation_characters, chars,
        true_codes, true_lengths, grammar, runtime_models["TRUE"],
    )
    matched = json.loads(MATCHED_C5X.read_text(encoding="utf-8"))
    matched_bpc = float(matched["arms"]["TRUE"]["estimated_character_bpc"])
    gates = {
        "true_exact_word_collision_zero": word_audits["TRUE"]["exact_signature_collisions"] == 0,
        "true_model_word_collision_zero": word_audits["TRUE"]["model_state_collisions"] == 0,
        "true_beats_matched_c5x": arms["TRUE"]["estimated_character_bpc"] < matched_bpc,
        "true_relation_split_selected": arms["TRUE"]["relation_split_audit"]["total"] > 0,
        "true_beats_shuffle_character_bpc": (
            arms["TRUE"]["estimated_character_bpc"]
            < arms["SHUFFLE"]["estimated_character_bpc"]
        ),
        "legal_generation": generation["legal_complete"],
        "generation_special_fraction_le_0_30": generation["special_fraction"] <= 0.30,
        "generation_unique_fraction_gt_0_10": generation["unique_character_fraction"] > 0.10,
        "prefix_free_legal_grammar": bool(grammar.audit["prefix_free"]),
    }
    verdict = (
        "PASS_GLIM4_01_RELATIONAL_XOR_SCOUT"
        if all(gates.values()) else "HOLD_GLIM4_01_RELATIONAL_XOR_SCOUT"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "algorithm": {
            "state": "same C5X last-256 raw GLIM bits and eight boundary slots",
            "added_model_features": "adjacent codeword same-offset XOR and both-valid bits",
            "learner": "unchanged C5X two-fold residual law learner",
        },
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "cache_sha256": base.sha256_file(args.cache),
            "matched_c5x_sha256": base.sha256_file(MATCHED_C5X),
            "train_ids_sha256": base.array_sha256(train_ids),
            "calibration_ids_sha256": base.array_sha256(calibration_ids),
            "test_ids_sha256": base.array_sha256(test_ids),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "legal_grammar_audit": grammar.audit,
        },
        "word_state_audits": word_audits,
        "arms": arms,
        "matched_c5x_true_character_bpc": matched_bpc,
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
            f"[{name}] char_bpc={row['estimated_character_bpc']:.6f} "
            f"relation_splits={row['relation_split_audit']['total']} "
            f"ownership={(arms['SHUFFLE']['estimated_character_bpc'] - arms['TRUE']['estimated_character_bpc']):+.6f}",
            flush=True,
        )
    print(f"[GEN] {generation['continuation']!r}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
