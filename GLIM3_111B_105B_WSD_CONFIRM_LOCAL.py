#!/usr/bin/env python3
"""GLIM3 111B: untouched-document confirmation of the selected 105B Q3 transition."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_111A_J25_WSD_REPECHAGE_LOCAL as a111


CODE_VERSION = "GLIM3_111B_105B_WSD_CONFIRM_LOCAL"
CARD_PATH = Path("GLIM3_111B_실험카드.md")
DEFAULT_RESULTS = Path("glim3_111b_105b_wsd_confirm_results.json")
PRIMARY = "105b_transition_q3_bits"
MAX_PAIRS = 2_048
MIN_PAIRS = 1_024
MIN_GROUPS = 128


def confirmation_document(document_id: str) -> bool:
    return a111.stable_int(a111.AUDIT_SALT, document_id) % 100 < 80


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    checkpoint = Path(args.checkpoint).resolve()
    archive = Path(args.archive).resolve()
    results_path = Path(args.results).resolve()
    card = CARD_PATH.resolve()
    for path in (checkpoint, archive, card):
        if not path.is_file():
            raise FileNotFoundError(path)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, metadata, char_to_id, _ = gen.load_checkpoint(checkpoint, device)
    original_selector = a111.audit_document
    a111.audit_document = confirmation_document
    try:
        occurrences_all, data_audit = a111.collect_occurrences(archive, char_to_id)
    finally:
        a111.audit_document = original_selector
    pairs, pair_audit = a111.build_pairs(occurrences_all, args.max_pairs)
    used_uids = sorted({uid for pair in pairs for uid in (pair.anchor, pair.positive, pair.negative)})
    all_by_uid = {row.uid: row for row in occurrences_all}
    occurrences = [all_by_uid[uid] for uid in used_uids]
    del occurrences_all, all_by_uid
    gc.collect()
    print(
        f"[111B-DATA] pairs={len(pairs):,} groups={pair_audit['scored_groups']:,} "
        f"occurrences={len(occurrences):,}"
    )
    uid_to_index = {row.uid: index for index, row in enumerate(occurrences)}
    arms, state_audit = a111.encode_representations(model, occurrences, char_to_id, device)
    del model
    gc.collect()
    scored: dict[str, Any] = {}
    packed_mismatches = 0
    names = (*a111.BASELINE_ARMS, PRIMARY)
    for index, name in enumerate(names):
        metric, by_group = a111.preference_metrics(arms[name], pairs, uid_to_index)
        metric["cluster_bootstrap"] = a111.cluster_bootstrap(
            by_group, a111.SEED + 111_000 + index
        )
        mismatch = a111.packed_parity(arms[name], pairs, uid_to_index)
        metric["packed_xnor_mismatches"] = mismatch
        packed_mismatches += mismatch
        scored[name] = metric
    control_preferences = []
    first_control_audit = None
    for repeat in range(a111.CONTROL_REPEATS):
        mapping, audit = a111.derangement_mapping(
            occurrences, a111.SEED + 120_000 + repeat
        )
        if first_control_audit is None:
            first_control_audit = audit
        metric, _ = a111.preference_metrics(
            arms[PRIMARY], pairs, uid_to_index, mapping
        )
        control_preferences.append(metric["paired_preference"])
    control_p95 = float(np.quantile(control_preferences, 0.95))
    strongest_baseline = max(
        scored[name]["paired_preference"] for name in a111.BASELINE_ARMS
    )
    primary = scored[PRIMARY]
    address_audit = a111.exact_address_audit(occurrences)
    gates = {
        "enough_pairs": len(pairs) >= MIN_PAIRS,
        "enough_groups": pair_audit["scored_groups"] >= MIN_GROUPS,
        "split_disjoint_by_construction": True,
        "same_surface_pos": pair_audit["same_surface_and_pos_fraction"] == 1.0,
        "three_document_disjoint": pair_audit["three_document_disjoint_fraction"] == 1.0,
        "bootstrap_low_above_chance": primary["cluster_bootstrap"]["ci95_low"] > 0.5,
        "beats_matched_control_p95": primary["paired_preference"] > control_p95,
        "beats_strongest_endpoint_by_0p01": primary["paired_preference"] - strongest_baseline >= 0.01,
        "positive_score_gap": primary["mean_score_gap"] > 0.0,
        "fixed_grid_exact": state_audit["fixed_grid_mismatches"] == 0,
        "packed_xnor_exact": packed_mismatches == 0,
        "exact_address_collision_free": address_audit["collisions"] == 0,
        "v_squared_storage_zero": True,
    }
    verdict = (
        "105B_Q3_TRANSITION_NATURAL_WSD_CONFIRM_PASS"
        if all(gates.values())
        else "105B_Q3_TRANSITION_NATURAL_WSD_CONFIRM_FAIL"
    )
    payload = {
        "code_version": CODE_VERSION,
        "experiment_card": {"path": str(card), "sha256": a111.sha256_file(card)},
        "adaptive_selection_disclosure": {
            "selection_source": "GLIM3_111A untouched 20pct development partition",
            "selected_arm": PRIMARY,
            "confirmation_partition": "same hash value below 80; no 111A state scores opened",
            "document_overlap_possible": False,
        },
        "inputs": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": a111.sha256_file(checkpoint),
            "archive": str(archive),
            "archive_sha256": a111.sha256_file(archive),
            "device": str(device),
            "checkpoint_bpc": metadata["validation_bpc"],
        },
        "registration": {
            "max_pairs": args.max_pairs,
            "max_pairs_per_group": a111.MAX_PAIRS_PER_GROUP,
            "control_repeats": a111.CONTROL_REPEATS,
            "bootstrap_repeats": a111.BOOTSTRAP_REPEATS,
            "primary_arm": PRIMARY,
        },
        "data_audit": data_audit,
        "pair_audit": pair_audit,
        "state_audit": state_audit,
        "address_audit": address_audit,
        "arms": scored,
        "control": {
            "preference_p95": control_p95,
            "preferences": control_preferences,
            "first_control_audit": first_control_audit,
        },
        "comparison": {
            "strongest_endpoint_preference": strongest_baseline,
            "primary_minus_strongest_endpoint": primary["paired_preference"] - strongest_baseline,
            "primary_minus_control_p95": primary["paired_preference"] - control_p95,
        },
        "gates": gates,
        "verdict": verdict,
        "claims": {
            "natural_wsd_representation_only": True,
            "bpc_or_generation_tested": False,
            "external_model": None,
            "v_squared_table": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    a111.atomic_json_dump(payload, results_path)
    print(f"[111B-VERDICT] {verdict}")
    print(json.dumps(payload["comparison"], ensure_ascii=False, indent=2))
    print(f"[111B-SAVE] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(a111.DEFAULT_CHECKPOINT))
    parser.add_argument("--archive", default=str(a111.DEFAULT_ARCHIVE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

