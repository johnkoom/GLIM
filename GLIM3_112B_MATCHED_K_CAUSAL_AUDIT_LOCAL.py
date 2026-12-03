#!/usr/bin/env python3
"""Post-hoc causal audit for GLIM3 112B with a cell-count-matched control."""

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


CODE_VERSION = "GLIM3_112B_MATCHED_K_CAUSAL_AUDIT_LOCAL"
CARD_PATH = Path("GLIM3_112B_MATCHED_K_감사카드.md")
DEFAULT_RESULTS = Path("glim3_112b_matched_k_causal_audit_results.json")
BOOTSTRAP_REPEATS = 10_000
PERMUTATION_REPEATS = 1_000
SEED = 112_299


def fit_farthest_bank_k(
    signatures: np.ndarray,
    train_indices: list[int],
    target_cells: int,
) -> a112.CellBank:
    if not 1 <= target_cells <= min(a112.MAX_CELLS, len(train_indices)):
        raise ValueError("invalid matched target cell count")
    order = list(train_indices)
    seeds = [order[0]]
    while len(seeds) < target_cells:
        candidates = [index for index in order if index not in seeds]
        nearest = a112.similarities(
            signatures[candidates], signatures[seeds]
        ).max(axis=1)
        seeds.append(candidates[int(np.argmin(nearest))])
    prototypes = signatures[seeds].copy()
    counters = np.where(prototypes, 1, -1).astype(np.int8)
    support = np.ones(len(seeds), dtype=np.int32)
    rows = signatures[order]
    bipolar = np.where(rows, 1, -1).astype(np.int16)
    for _ in range(a112.KMODES_PASSES):
        assigned = np.argmax(a112.similarities(rows, prototypes), axis=1)
        next_prototypes = prototypes.copy()
        next_counters = np.zeros_like(counters)
        next_support = np.zeros_like(support)
        for cell in range(len(seeds)):
            selected = bipolar[assigned == cell]
            next_support[cell] = len(selected)
            if len(selected) == 0:
                next_counters[cell] = counters[cell]
                continue
            summed = selected.sum(axis=0)
            clipped = np.clip(summed, -31, 31).astype(np.int8)
            next_counters[cell] = clipped
            positive = clipped > 0
            tied = clipped == 0
            positive[tied] = prototypes[cell, tied]
            next_prototypes[cell] = positive
        prototypes = next_prototypes
        counters = next_counters
        support = next_support
    return a112.CellBank(prototypes, counters, support, seeds)


def build_matched_assignments(
    signatures: np.ndarray,
    occurrences: list[a112.Occurrence],
    training_uids: dict[tuple[int, str], list[str]],
    pairs: list[a112.Pair],
    target_banks: dict[tuple[int, str], a112.CellBank],
) -> tuple[dict[tuple[int, str, str], int], dict[str, Any]]:
    uid_to_index = {row.uid: index for index, row in enumerate(occurrences)}
    eval_uids: dict[tuple[int, str], set[str]] = defaultdict(set)
    for pair in pairs:
        eval_uids[(pair.fold, pair.group[0])].update(
            (pair.anchor, pair.positive, pair.negative)
        )
    assignments: dict[tuple[int, str, str], int] = {}
    packed_mismatches = 0
    target_counts = []
    matched_counts = []
    for key in sorted(training_uids):
        train_indices = [uid_to_index[uid] for uid in training_uids[key]]
        target_cells = len(target_banks[key].prototypes)
        bank = fit_farthest_bank_k(
            signatures, train_indices, target_cells
        )
        target_counts.append(target_cells)
        matched_counts.append(len(bank.prototypes))
        uids = sorted(eval_uids[key])
        indices = [uid_to_index[uid] for uid in uids]
        assigned, mismatch = a112.assign_cells(signatures, indices, bank)
        packed_mismatches += mismatch
        for uid, cell in zip(uids, assigned.tolist()):
            assignments[(key[0], key[1], uid)] = int(cell)
    return assignments, {
        "banks": len(target_counts),
        "target_cells": int(sum(target_counts)),
        "matched_cells": int(sum(matched_counts)),
        "per_bank_counts_equal": target_counts == matched_counts,
        "median_cells": float(np.median(matched_counts)),
        "packed_assignment_mismatches": packed_mismatches,
    }


def pair_outcomes(
    assignments: dict[tuple[int, str, str], int],
    pairs: list[a112.Pair],
) -> np.ndarray:
    values = np.empty(len(pairs), dtype=np.float64)
    for index, pair in enumerate(pairs):
        form = pair.group[0]
        anchor = assignments[(pair.fold, form, pair.anchor)]
        positive = assignments[(pair.fold, form, pair.positive)]
        negative = assignments[(pair.fold, form, pair.negative)]
        values[index] = 0.5 * (
            float(anchor == positive) + float(anchor != negative)
        )
    return values


def paired_cluster_bootstrap(
    candidate: np.ndarray,
    control: np.ndarray,
    pairs: list[a112.Pair],
) -> dict[str, float]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for pair, difference in zip(pairs, candidate - control):
        grouped[pair.group].append(float(difference))
    values = [
        np.asarray(grouped[key], dtype=np.float64) for key in sorted(grouped)
    ]
    rng = np.random.default_rng(SEED)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        selected = rng.integers(0, len(values), size=len(values))
        samples[repeat] = np.concatenate(
            [values[index] for index in selected]
        ).mean()
    return {
        "mean_difference": float((candidate - control).mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "probability_above_zero": float(np.mean(samples > 0.0)),
    }


def fold_scores(
    candidate: np.ndarray,
    control: np.ndarray,
    pairs: list[a112.Pair],
) -> dict[str, Any]:
    output = {}
    for fold in range(a112.FOLDS):
        selected = np.asarray([pair.fold == fold for pair in pairs])
        output[str(fold)] = {
            "pairs": int(selected.sum()),
            "two_hit": float(candidate[selected].mean()),
            "matched_k": float(control[selected].mean()),
            "difference": float((candidate[selected] - control[selected]).mean()),
        }
    return output


def self_test() -> dict[str, Any]:
    toy = np.asarray(
        [[0, 0, 0], [0, 0, 1], [1, 1, 1], [1, 1, 0]],
        dtype=np.bool_,
    )
    for cells in (1, 2, 3, 4):
        bank = fit_farthest_bank_k(toy, [0, 1, 2, 3], cells)
        if len(bank.prototypes) != cells:
            raise AssertionError("matched K")
    return {"matched_k_exact": True}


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
        raise RuntimeError("registered 112B state cache mismatch")
    arms, state_audit = cached
    primary_assignments, primary_audit, primary_banks = (
        b112.build_resonance_assignments(
            arms[a112.PRIMARY], occurrences, training_uids, pairs
        )
    )
    matched_assignments, matched_audit = build_matched_assignments(
        arms[a112.PRIMARY],
        occurrences,
        training_uids,
        pairs,
        primary_banks,
    )
    primary_metric, _ = a112.pair_metrics(primary_assignments, pairs)
    matched_metric, _ = a112.pair_metrics(matched_assignments, pairs)
    primary_outcomes = pair_outcomes(primary_assignments, pairs)
    matched_outcomes = pair_outcomes(matched_assignments, pairs)
    paired = paired_cluster_bootstrap(
        primary_outcomes, matched_outcomes, pairs
    )

    permutation_scores = np.empty(PERMUTATION_REPEATS, dtype=np.float64)
    for repeat in range(PERMUTATION_REPEATS):
        deranged, _ = a112.deranged_assignment_control(
            primary_assignments, pairs, SEED + 100_000 + repeat
        )
        metric, _ = a112.pair_metrics(deranged, pairs)
        permutation_scores[repeat] = metric["balanced_accuracy"]
    empirical_p = float(
        (1 + np.sum(permutation_scores >= primary_metric["balanced_accuracy"]))
        / (PERMUTATION_REPEATS + 1)
    )
    gates = {
        "same_registered_pairs": (
            len(pairs) == a112.MAX_PAIRS
            and pair_audit["scored_groups"] == 141
        ),
        "matched_cell_counts_exact": matched_audit["per_bank_counts_equal"],
        "candidate_minus_matched_k_at_least_0p01": (
            paired["mean_difference"] >= 0.01
        ),
        "paired_bootstrap_low_above_zero": paired["ci95_low"] > 0.0,
        "permutation_p_below_0p05": empirical_p < 0.05,
        "fixed_grid_exact": state_audit["fixed_grid_mismatches"] == 0,
        "packed_xnor_exact": (
            primary_audit["packed_assignment_mismatches"]
            + matched_audit["packed_assignment_mismatches"]
            == 0
        ),
    }
    if (
        gates["candidate_minus_matched_k_at_least_0p01"]
        and gates["paired_bootstrap_low_above_zero"]
    ):
        verdict = "TWO_HIT_RESONANCE_ADDED_VALUE_SUPPORTED"
    elif paired["mean_difference"] > 0:
        verdict = "TWO_HIT_RESONANCE_DIRECTIONAL_NOT_CAUSAL"
    else:
        verdict = "TWO_HIT_GAIN_EXPLAINED_BY_CELL_COUNT"
    payload = {
        "code_version": CODE_VERSION,
        "posthoc_audit_does_not_change_112b_verdict": True,
        "audit_card": {
            "path": str(card),
            "sha256": a112.sha256_file(card),
            "written_after_112b_before_matched_k_scores": True,
        },
        "inputs": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "archive": str(archive),
            "archive_sha256": archive_sha,
            "cache": str(cache),
            "cache_sha256": a112.sha256_file(cache),
            "checkpoint_bpc": metadata["validation_bpc"],
        },
        "registration": {
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "permutation_repeats": PERMUTATION_REPEATS,
        },
        "verification": verification,
        "data_audit": data_audit,
        "pair_audit": pair_audit,
        "selection_audit": selection_audit,
        "primary_metric": primary_metric,
        "matched_k_metric": matched_metric,
        "matched_k_audit": matched_audit,
        "paired_cluster_bootstrap": paired,
        "fold_scores": fold_scores(
            primary_outcomes, matched_outcomes, pairs
        ),
        "permutation": {
            "repeats": PERMUTATION_REPEATS,
            "mean": float(permutation_scores.mean()),
            "p95": float(np.quantile(permutation_scores, 0.95)),
            "p99": float(np.quantile(permutation_scores, 0.99)),
            "empirical_one_sided_p": empirical_p,
        },
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": {
            "posthoc_not_registered_promotion": True,
            "bpc_or_generation_tested": False,
            "meaning_names_learned": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    a112.atomic_json_dump(payload, results_path)
    print(f"[112B-AUDIT] {verdict}")
    print(
        json.dumps(
            {
                "primary": primary_metric,
                "matched_k": matched_metric,
                "paired": paired,
                "permutation": payload["permutation"],
                "folds": payload["fold_scores"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"[112B-AUDIT-SAVE] {results_path}")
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

