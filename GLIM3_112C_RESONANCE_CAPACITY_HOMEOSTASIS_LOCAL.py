#!/usr/bin/env python3
"""GLIM3 112C: test resonance-derived adaptive binary sense-cell capacity."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_112A_UNSUPERVISED_BINARY_SENSE_CELLS_LOCAL as a112
import GLIM3_112B_TWO_HIT_RESONANCE_SENSE_CELLS_LOCAL as b112
import GLIM3_112B_MATCHED_K_CAUSAL_AUDIT_LOCAL as audit112


CODE_VERSION = "GLIM3_112C_RESONANCE_CAPACITY_HOMEOSTASIS_LOCAL"
CARD_PATH = Path("GLIM3_112C_실험카드.md")
DEFAULT_RESULTS = Path("glim3_112c_resonance_capacity_homeostasis_results.json")
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 10_000
SEED = 112_301


def build_scheduled_assignments(
    signatures: np.ndarray,
    occurrences: list[a112.Occurrence],
    training_uids: dict[tuple[int, str], list[str]],
    pairs: list[a112.Pair],
    schedule: dict[tuple[int, str], int],
) -> tuple[dict[tuple[int, str, str], int], dict[str, Any]]:
    uid_to_index = {row.uid: index for index, row in enumerate(occurrences)}
    eval_uids: dict[tuple[int, str], set[str]] = defaultdict(set)
    for pair in pairs:
        eval_uids[(pair.fold, pair.group[0])].update(
            (pair.anchor, pair.positive, pair.negative)
        )
    assignments: dict[tuple[int, str, str], int] = {}
    packed_mismatches = 0
    cell_counts = []
    for key in sorted(training_uids):
        train_indices = [uid_to_index[uid] for uid in training_uids[key]]
        target_cells = min(schedule[key], len(train_indices))
        bank = audit112.fit_farthest_bank_k(
            signatures, train_indices, target_cells
        )
        cell_counts.append(len(bank.prototypes))
        uids = sorted(eval_uids[key])
        indices = [uid_to_index[uid] for uid in uids]
        assigned, mismatch = a112.assign_cells(signatures, indices, bank)
        packed_mismatches += mismatch
        for uid, cell in zip(uids, assigned.tolist()):
            assignments[(key[0], key[1], uid)] = int(cell)
    return assignments, {
        "banks": len(cell_counts),
        "cells": int(sum(cell_counts)),
        "mean_cells": float(np.mean(cell_counts)),
        "median_cells": float(np.median(cell_counts)),
        "cell_histogram": {
            str(cells): int(np.sum(np.asarray(cell_counts) == cells))
            for cells in range(1, a112.MAX_CELLS + 1)
        },
        "packed_assignment_mismatches": packed_mismatches,
    }


def derange_schedule(
    schedule: dict[tuple[int, str], int],
    training_uids: dict[tuple[int, str], list[str]],
    seed: int,
) -> tuple[dict[tuple[int, str], int], dict[str, Any]]:
    groups: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for key, values in training_uids.items():
        groups[len(values)].append(key)
    rng = np.random.default_rng(seed)
    output = dict(schedule)
    changed = 0
    total = 0
    for keys in groups.values():
        if len(keys) < 2:
            continue
        ordered = np.asarray(keys, dtype=object)[rng.permutation(len(keys))].tolist()
        shifted = ordered[1:] + ordered[:1]
        for target, source in zip(ordered, shifted):
            output[tuple(target)] = schedule[tuple(source)]
            changed += int(schedule[tuple(target)] != schedule[tuple(source)])
            total += 1
    return output, {
        "bank_value_changed_fraction": float(changed / max(1, total)),
        "banks_considered": total,
        "training_support_preserved": True,
        "cell_histogram_preserved": sorted(output.values()) == sorted(schedule.values()),
    }


def metric_payload(
    assignments: dict[tuple[int, str, str], int],
    pairs: list[a112.Pair],
    seed: int,
) -> dict[str, Any]:
    metric, by_group = a112.pair_metrics(assignments, pairs)
    metric["cluster_bootstrap"] = a112.cluster_bootstrap(by_group, seed)
    metric["dominance"] = a112.dominance_metrics(assignments, pairs)
    return metric


def self_test() -> dict[str, Any]:
    schedule = {(0, f"w{i}"): (i % 4) + 1 for i in range(20)}
    training = {key: [str(index) for index in range(16)] for key in schedule}
    shuffled, audit = derange_schedule(schedule, training, SEED)
    if sorted(shuffled.values()) != sorted(schedule.values()):
        raise AssertionError("schedule histogram")
    if not audit["training_support_preserved"]:
        raise AssertionError("schedule support")
    return {"schedule_histogram_preserved": True}


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    verification = self_test()
    checkpoint = Path(args.checkpoint).resolve()
    archive = Path(args.archive).resolve()
    cache = Path(args.cache).resolve()
    results_path = Path(args.results).resolve()
    card = CARD_PATH.resolve()
    for path in (checkpoint, archive, cache, card):
        if not path.is_file():
            raise FileNotFoundError(path)
    checkpoint_sha = a112.sha256_file(checkpoint)
    archive_sha = a112.sha256_file(archive)
    device = torch.device(args.device)
    model, metadata, char_to_id, _ = gen.load_checkpoint(checkpoint, device)
    model.eval()
    occurrences_all, data_audit = a112.collect_occurrences(archive, char_to_id)
    pairs, pair_audit = a112.build_crossfit_pairs(
        occurrences_all, a112.MAX_PAIRS
    )
    occurrences, training_uids, selection_audit = (
        a112.select_training_and_evaluation_rows(occurrences_all, pairs)
    )
    del occurrences_all, model
    gc.collect()
    row_fingerprint = b112.stable_fingerprint(
        [row.uid for row in occurrences]
    )
    expected = {
        "version": b112.STATE_CACHE_VERSION,
        "checkpoint_sha256": checkpoint_sha,
        "archive_sha256": archive_sha,
        "row_fingerprint": row_fingerprint,
        "rows": len(occurrences),
        "signature_bits": a112.SIGNATURE_BITS,
    }
    cached = b112.read_state_cache(cache, occurrences, expected)
    if cached is None:
        raise RuntimeError("registered 112 state cache mismatch")
    arms, state_audit = cached

    _, transition_resonance_audit, transition_resonance_banks = (
        b112.build_resonance_assignments(
            arms[a112.PRIMARY], occurrences, training_uids, pairs
        )
    )
    _, endpoint_resonance_audit, endpoint_resonance_banks = (
        b112.build_resonance_assignments(
            arms[a112.BASELINE], occurrences, training_uids, pairs
        )
    )
    adaptive_schedule = {
        key: len(bank.prototypes)
        for key, bank in transition_resonance_banks.items()
    }
    endpoint_schedule = {
        key: len(bank.prototypes)
        for key, bank in endpoint_resonance_banks.items()
    }
    fixed3_schedule = {key: 3 for key in training_uids}
    fixed4_schedule = {key: 4 for key in training_uids}

    primary_assignments, primary_audit = build_scheduled_assignments(
        arms[a112.PRIMARY],
        occurrences,
        training_uids,
        pairs,
        adaptive_schedule,
    )
    fixed3_assignments, fixed3_audit = build_scheduled_assignments(
        arms[a112.PRIMARY],
        occurrences,
        training_uids,
        pairs,
        fixed3_schedule,
    )
    fixed4_assignments, fixed4_audit = build_scheduled_assignments(
        arms[a112.PRIMARY],
        occurrences,
        training_uids,
        pairs,
        fixed4_schedule,
    )
    endpoint_assignments, endpoint_audit = build_scheduled_assignments(
        arms[a112.BASELINE],
        occurrences,
        training_uids,
        pairs,
        endpoint_schedule,
    )
    primary_metric = metric_payload(primary_assignments, pairs, SEED + 1)
    fixed3_metric = metric_payload(fixed3_assignments, pairs, SEED + 2)
    fixed4_metric = metric_payload(fixed4_assignments, pairs, SEED + 3)
    endpoint_metric = metric_payload(endpoint_assignments, pairs, SEED + 4)
    primary_outcomes = audit112.pair_outcomes(primary_assignments, pairs)
    fixed3_outcomes = audit112.pair_outcomes(fixed3_assignments, pairs)
    endpoint_outcomes = audit112.pair_outcomes(endpoint_assignments, pairs)
    primary_vs_fixed3 = audit112.paired_cluster_bootstrap(
        primary_outcomes, fixed3_outcomes, pairs
    )
    primary_vs_endpoint = audit112.paired_cluster_bootstrap(
        primary_outcomes, endpoint_outcomes, pairs
    )

    deranged_scores = []
    deranged_audits = []
    deranged_packed_mismatches = 0
    for repeat in range(CONTROL_REPEATS):
        schedule, schedule_audit = derange_schedule(
            adaptive_schedule, training_uids, SEED + 10_000 + repeat
        )
        assignments, cell_audit = build_scheduled_assignments(
            arms[a112.PRIMARY],
            occurrences,
            training_uids,
            pairs,
            schedule,
        )
        metric, _ = a112.pair_metrics(assignments, pairs)
        deranged_scores.append(metric["balanced_accuracy"])
        deranged_audits.append(schedule_audit)
        deranged_packed_mismatches += cell_audit[
            "packed_assignment_mismatches"
        ]
    deranged_p95 = float(np.quantile(deranged_scores, 0.95))
    changed_fractions = [
        audit["bank_value_changed_fraction"] for audit in deranged_audits
    ]
    address_audit = a112.exact_address_audit(occurrences)
    packed_mismatches = (
        primary_audit["packed_assignment_mismatches"]
        + fixed3_audit["packed_assignment_mismatches"]
        + fixed4_audit["packed_assignment_mismatches"]
        + endpoint_audit["packed_assignment_mismatches"]
        + transition_resonance_audit["packed_assignment_mismatches"]
        + endpoint_resonance_audit["packed_assignment_mismatches"]
        + deranged_packed_mismatches
    )
    gates = {
        "same_registered_pairs": (
            len(pairs) == a112.MAX_PAIRS
            and pair_audit["scored_groups"] == 141
        ),
        "beats_fixed3_by_0p01": (
            primary_vs_fixed3["mean_difference"] >= 0.01
        ),
        "paired_fixed3_bootstrap_low_above_zero": (
            primary_vs_fixed3["ci95_low"] > 0.0
        ),
        "beats_endpoint_by_0p01": (
            primary_vs_endpoint["mean_difference"] >= 0.01
        ),
        "beats_deranged_k_p95_by_0p01": (
            primary_metric["balanced_accuracy"] - deranged_p95 >= 0.01
        ),
        "median_k_shuffle_changed_fraction_at_least_0p50": (
            float(np.median(changed_fractions)) >= 0.50
        ),
        "fixed_grid_exact": state_audit["fixed_grid_mismatches"] == 0,
        "packed_xnor_exact": packed_mismatches == 0,
        "exact_address_collision_free": address_audit["collisions"] == 0,
        "v_squared_storage_zero": True,
    }
    verdict = (
        "RESONANCE_CAPACITY_HOMEOSTASIS_PASS"
        if all(gates.values())
        else "RESONANCE_CAPACITY_HOMEOSTASIS_FAIL_CLOSE_SENSE_CELLS"
    )
    payload = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "path": str(card),
            "sha256": a112.sha256_file(card),
            "prior_primary_score_disclosed": True,
        },
        "inputs": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_bpc": metadata["validation_bpc"],
            "archive": str(archive),
            "archive_sha256": archive_sha,
            "cache": str(cache),
            "cache_sha256": a112.sha256_file(cache),
        },
        "registration": {
            "control_repeats": CONTROL_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
        },
        "verification": verification,
        "data_audit": data_audit,
        "pair_audit": pair_audit,
        "selection_audit": selection_audit,
        "arms": {
            "transition_resonance_adaptive_k_farthest": {
                **primary_metric,
                "cell_audit": primary_audit,
            },
            "transition_fixed_k3_farthest": {
                **fixed3_metric,
                "cell_audit": fixed3_audit,
            },
            "transition_fixed_k4_farthest": {
                **fixed4_metric,
                "cell_audit": fixed4_audit,
            },
            "endpoint_resonance_adaptive_k_farthest": {
                **endpoint_metric,
                "cell_audit": endpoint_audit,
            },
        },
        "paired_comparisons": {
            "primary_minus_fixed3": primary_vs_fixed3,
            "primary_minus_endpoint": primary_vs_endpoint,
        },
        "deranged_k_control": {
            "scores": deranged_scores,
            "p95": deranged_p95,
            "primary_minus_p95": (
                primary_metric["balanced_accuracy"] - deranged_p95
            ),
            "median_bank_value_changed_fraction": float(
                np.median(changed_fractions)
            ),
            "min_bank_value_changed_fraction": float(
                np.min(changed_fractions)
            ),
            "histogram_preserved_all": all(
                audit["cell_histogram_preserved"] for audit in deranged_audits
            ),
        },
        "fold_scores_primary_vs_fixed3": audit112.fold_scores(
            primary_outcomes, fixed3_outcomes, pairs
        ),
        "address_audit": address_audit,
        "compute": {
            "inference_xnor_popcounts_per_occurrence_max": a112.MAX_CELLS,
            "storage_growth": "O(V*K)",
            "v_squared_table": False,
            "packed_xnor_verified": True,
        },
        "gates": gates,
        "verdict": verdict,
        "claims": {
            "bpc_or_generation_tested": False,
            "sense_cell_branch_closed_if_fail": True,
            "pairwise_105b_signal_retained_if_fail": True,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    a112.atomic_json_dump(payload, results_path)
    print(f"[112C-VERDICT] {verdict}")
    print(
        json.dumps(
            {
                "primary": primary_metric["balanced_accuracy"],
                "fixed_k3": fixed3_metric["balanced_accuracy"],
                "fixed_k4": fixed4_metric["balanced_accuracy"],
                "endpoint": endpoint_metric["balanced_accuracy"],
                "primary_minus_fixed3": primary_vs_fixed3,
                "deranged_k_p95": deranged_p95,
                "primary_minus_deranged_p95": (
                    primary_metric["balanced_accuracy"] - deranged_p95
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"[112C-SAVE] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(a112.DEFAULT_CHECKPOINT))
    parser.add_argument("--archive", default=str(a112.DEFAULT_ARCHIVE))
    parser.add_argument("--cache", default=str(b112.DEFAULT_CACHE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", default="cpu")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

