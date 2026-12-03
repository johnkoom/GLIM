#!/usr/bin/env python3
"""Causal ablation of adjacent XOR/valid relation columns in the 100k model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_C5X_EXTRA_STATE_CAUSAL_ABLATION as restore
import GLIM4_01_RELATIONAL_XOR_BIT_FLOW_LOCAL as relation
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "GLIM4_01_RELATIONAL_XOR_BIT_FLOW_SMALL.json"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_RELATIONAL_XOR_CAUSAL_ABLATION_100K.json"
SCHEMA = "GLIM4_01_RELATIONAL_XOR_CAUSAL_ABLATION_V1"
SEED = 40_101_439


def audit_arm(name, ids, codes, lengths, grammar, source_arm, config):
    bits, choices, nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    positions = base.sample_positions(
        choices, anchors, int(config["history_width"]), int(config["test_examples"])
    )
    matrix = relation.relational_history_matrix(
        ids, codes, lengths, anchors, positions,
        int(config["history_width"]), int(config["max_back"]), int(config["slot_bits"]),
    )
    selected_nodes = nodes[positions]
    targets = bits[positions]
    model = restore.restore_model(
        source_arm["model"], int(config["minimum_calibration_support"])
    )
    clean = restore.predict_losses(matrix, selected_nodes, targets, model)
    relation_columns = np.asarray(
        [
            index for index, row in enumerate(model["descriptors"])
            if str(row["channel"]).startswith("adjacent_")
        ],
        dtype=np.int64,
    )
    permutation = causal.node_conditional_permutation(
        selected_nodes, SEED + (0 if name == "TRUE" else 1)
    )
    shuffled = matrix.copy()
    shuffled[:, relation_columns] = matrix[permutation][:, relation_columns]
    ablated = restore.predict_losses(shuffled, selected_nodes, targets, model)
    stored = float(source_arm["learned_choice_bit_bpc"])
    replayed = float(np.mean(clean))
    return {
        "arm": name,
        "examples": len(targets),
        "relation_columns": len(relation_columns),
        "stored_choice_bit_bpc": stored,
        "replayed_choice_bit_bpc": replayed,
        "clean_replay_absolute_error": abs(stored - replayed),
        "relation_split_audit": source_arm["relation_split_audit"],
        "shuffle_contract": "all adjacent_xor/both_valid columns permuted within grammar node",
        "relation_shuffle": causal.block_ci(ablated - clean) | {
            "ablated_bpc": float(np.mean(ablated)),
        },
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    source = json.loads(args.source.read_text(encoding="utf-8"))
    config = source["config"]
    payload = np.load(config["cache"], allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    frequency = np.bincount(
        all_train[: int(config["word_audit_chars"])], minlength=len(chars)
    )
    shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True
    )
    grammar = base.LegalGrammar(
        [character for character in chars if not g712.is_hangul(character)]
    )
    ids = all_val[: int(config["test_chars"])]
    arms = {
        "TRUE": audit_arm(
            "TRUE", ids, true_codes, true_lengths, grammar,
            source["arms"]["TRUE"], config,
        ),
        "SHUFFLE": audit_arm(
            "SHUFFLE", ids, shuffle_codes, shuffle_lengths, grammar,
            source["arms"]["SHUFFLE"], config,
        ),
    }
    gates = {
        "clean_replay_exact": all(
            row["clean_replay_absolute_error"] < 1e-12 for row in arms.values()
        ),
        "true_relation_shuffle_hurts": arms["TRUE"]["relation_shuffle"]["delta_bpc"] > 0.0,
        "true_relation_shuffle_ci_positive": arms["TRUE"]["relation_shuffle"]["ci95_low"] > 0.0,
    }
    verdict = (
        "PASS_ADJACENT_XOR_RELATION_CAUSAL"
        if all(gates.values()) else "HOLD_ADJACENT_XOR_RELATION_CAUSAL"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "source": str(args.source.resolve()),
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "source_sha256": base.sha256_file(args.source),
            "cache_sha256": base.sha256_file(Path(config["cache"])),
            "test_ids_sha256": base.array_sha256(ids),
        },
        "arms": arms,
        "true_minus_shuffle_relation_delta_bpc": (
            arms["TRUE"]["relation_shuffle"]["delta_bpc"]
            - arms["SHUFFLE"]["relation_shuffle"]["delta_bpc"]
        ),
        "gates": gates,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, row in arms.items():
        audit = row["relation_shuffle"]
        print(
            f"[{name}] delta={audit['delta_bpc']:+.6f} "
            f"CI=[{audit['ci95_low']:+.6f},{audit['ci95_high']:+.6f}]",
            flush=True,
        )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
